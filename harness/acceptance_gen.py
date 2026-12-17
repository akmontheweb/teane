"""LLM-backed acceptance-scenario generator (ADR-0006, ADR-0016).

Given a story and its acceptance criteria, this says which checks each criterion
needs — ``api``, ``screen``, both, or ``not-runtime`` — and writes the API
scenario: an in-process HTTP test (pytest + the app's test client, real
collaborators, seeded DB) that the build loop runs without a browser or a
deploy. No screen test is written here: one written before its screen exists
would have to guess the buttons and labels (ADR-0016).

Design notes:
  * The generator core (:func:`generate_acceptance_scenarios`) is async and takes
    an injected ``gateway`` + budget, mirroring the structured-JSON dispatch in
    ``harness/decomposition.py``. That makes it unit-testable with a fake gateway
    and callable both standalone (the Phase-0 preview) and, later, from the async
    test pipeline / the Phase-1 ``acceptance_node``.
  * :func:`fallback_acceptance_scenarios` is the offline path (no gateway): it
    emits honest, clearly-marked TODO scaffolds — never a green-looking
    tautology. It exists so the layout/validation/rendering is exercisable
    without hitting the LLM, not as a substitute for it.
  * :func:`validate_scenarios` rejects the failure modes that make a scenario a
    rubber stamp: a missing/weak assertion, an ``assert True``-style tautology,
    or a ``verifies`` that doesn't map to a real AC.

Nothing here is wired as a default; ADR-0006 keeps ``acceptance.*`` off until the
output is eyeballed on a real story (the Phase-0 "measure before wiring" gate).
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, Optional

from harness import api_contract, spec_criteria

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------

# The repository or process, not the running app: "Given the project runs CI,
# dependency scanning fails on high vulnerabilities". lumina-run24-20260929-2327
# could only say API or screen, so that criterion became an integration test
# reading .github/workflows/ci.yml from the working directory. Repair may not
# write .github/, so it created a three-line pyproject.toml holding the string
# the test looked for, and broke the app's editable install.
CHECK_NOT_RUNTIME = "not-runtime"

# Config defaults — every cap is config-driven (see config/config.json
# ``acceptance``); these are the fall-throughs when a key is absent.
_DEFAULT_MAX_SCENARIOS_PER_STORY = 24
_DEFAULT_INTEGRATION_DIR = os.path.join("tests", "acceptance")
# Loopback base URL (with a port) the generated conftest hands the TestClient, so
# apps enforcing a loopback+port Host policy accept in-process requests.
_ACCEPTANCE_BASE_URL = "http://127.0.0.1:8000"

#: Marker written into the generated conftest's module docstring. The review
#: of repair's test edits exempts the file that carries it (fixtures only, no
#: assertions), so it is part of the contract between the two — do not reword
#: it in isolation.
GENERATED_CONFTEST_MARKER = "AUTO-GENERATED acceptance conftest (ADR-0006)"

# The exact placeholder the Phase-4 scaffold emitted — a scenario whose only
# assertion is "the page has a non-empty title" is not a verification of
# anything, so we reject it outright.
# Tautological assertions that pass regardless of behaviour.
_TAUTOLOGY_RES = (
    re.compile(r"\bassert\s+True\b"),
    re.compile(r"\bassert\s+1\b(?!\d)"),
    re.compile(r"\bassert\s+(\w+)\s*==\s*\1\b"),  # assert x == x
)


# ---------------------------------------------------------------------------
# Context — what the generator sees for one story
# ---------------------------------------------------------------------------


@dataclass
class StoryAcceptanceContext:
    """Everything the generator needs to write real assertions for one story.

    Unlike Phase-3's ``SchemaContext`` (which carries AC *keys* only), this
    carries the AC *prose* (``text``) plus discovered routes and data-model /
    architecture excerpts — an LLM cannot assert against a criterion it can only
    see by key.
    """

    story_key: str
    title: str
    description: str
    acceptance_criteria: list[dict[str, Any]] = field(default_factory=list)
    """Each item: ``{"ac_key": "STORY-001.AC-3", "text": "Reject a future ..."}``."""
    routes: list[dict[str, str]] = field(default_factory=list)
    """Best-effort discovered HTTP routes: ``{"method": "POST", "path": "/contacts"}``."""
    data_model_excerpt: str = ""
    architecture_excerpt: str = ""
    #: The architecture's API contract block, whole (:mod:`harness.api_contract`).
    api_contract: str = ""
    #: What the story's layer asks of its tests (ADR-0019), or ``""``.
    layer_note: str = ""
    criteria_as_specified: str = ""
    """The story's criteria AS WRITTEN in the specification — the full
    Given/When/Then, not the one-line titles the DB stores.

    ``acceptance_criteria`` above carries titles: "Upcoming birthdays are
    shown sorted by next occurrence". The specification carries the actual
    criterion: "Given the application clock is set to 2026-01-15T00:00:00Z
    / And Alice has date_of_birth 1990-01-16 / Then Alice appears with
    next_birthday_date 2026-01-16 and days_left 1 / And Alice appears
    before Bob / And Carol does not appear".

    Every concrete fact a scenario needs — the date to pin, the rows to
    seed, the expected values, the ordering, the exclusion — is in the
    second and absent from the first. Without it the generator invents its
    own data and its own expectations, which is where the envelope guesses,
    the out-of-window dates and the impossible orderings came from across
    lumina runs 11-22."""
    cross_cutting_rules: str = ""
    """The requirements document's cross-cutting head — product decisions,
    assumptions, data model, time/date semantics, API conventions, error
    shapes, test conventions. Everything above the first requirement heading.

    Without it the generator writes scenarios that cannot pass, because the
    rule governing them is invisible. lumina-run17-20260924-2351: the
    leap-day criterion was verified through ``GET /api/birthdays/upcoming``,
    which returns a 30-DAY window (spec: "Only birthdays with days_left from
    0 through 30 inclusive are shown"). A birthday five months out is
    correctly absent, ``next(...)`` raised StopIteration, and the run ended
    with repair chasing a defect that did not exist. The same blindness
    produced run 15's seeded name the validator rejects."""
    stack: dict[str, Any] = field(default_factory=dict)
    """Backend/frontend/db hints, e.g. ``{"backend": "fastapi", "db": "sqlite"}``."""
    response_models: dict[str, list[str]] = field(default_factory=dict)
    """Response-schema class name → its field names, read off the code.

    The generator otherwise sees only ``METHOD /path`` and has to INVENT the
    response body's keys from the criterion prose, while the unit-test
    generator reads the real schema source. When the two guesses differ the
    build cannot satisfy both (lumina 969f8e1c: acceptance asserted
    ``body['items']``, ``server/tests/test_main.py`` asserted
    ``"birthdays" in body``, and renaming the key to please one broke the
    other until the run died).
    """

    scenario_feedback: dict[str, list[str]] = field(default_factory=dict)
    """AC key → why earlier scenarios for it were ruled wrong
    (:func:`load_scenario_feedback`). Shown on every later generation of that
    criterion, so a rewrite is not undone by the next pass's fresh one."""
    db_tables: dict[str, list[str]] = field(default_factory=dict)
    """Real table name → column definitions, read off the code
    (:func:`discover_db_tables`). What ``client.seed`` inserts into: the
    spec's "Employee table" is the app's ``employees``."""

    def ac_keys(self) -> set[str]:
        return {a.get("ac_key", "") for a in self.acceptance_criteria if a.get("ac_key")}


# ---------------------------------------------------------------------------
# Result shape
# ---------------------------------------------------------------------------


@dataclass
class AcceptanceScenario:
    """One generated API scenario."""

    verifies: str          # STORY-001.AC-3
    name: str
    body: str              # pytest test body
    rationale: str = ""    # short note: what it checks
    on_disk: bool = False
    """The suite already holds this test; it is run as it stands there."""

    def to_dict(self) -> dict[str, Any]:
        return {
            "verifies": self.verifies,
            "name": self.name,
            "body": self.body,
            "rationale": self.rationale,
        }


@dataclass
class AcceptanceGenResult:
    """Validated scenarios for one story, plus the leftover budget and drops."""

    story_key: str
    scenarios: list[AcceptanceScenario] = field(default_factory=list)
    budget_remaining_usd: float = 0.0
    dropped: list[dict[str, str]] = field(default_factory=list)
    """Rejected candidates: ``{"verifies": ..., "reason": ...}``."""
    source: str = "llm"    # "llm" | "fallback"
    not_runtime: dict[str, str] = field(default_factory=dict)
    """AC key → the model's rationale, for criteria classified not-runtime.
    They have no scenarios, so this is the only place the verdict survives."""
    checks: dict[str, set[str]] = field(default_factory=dict)
    """AC key → the checks the model says the criterion needs (ADR-0016)."""


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

#: Substituted into :data:`_SYSTEM_PROMPT_TEMPLATE` when the conftest really does
#: hand each test its own database.
_DB_ISOLATED_RULE = """\
- Each test gets a FRESH ISOLATED database, so state from other scenarios can \
  never leak in. You may assert on collection totals and assert emptiness \
  directly for an "empty state" criterion."""

#: Substituted when DB isolation could NOT be arranged. The generator previously
#: shipped the isolated wording unconditionally, which is what licensed
#: ``assert len(items) == 3`` against a database shared by the whole suite —
#: lumina session 01a079dc, where that assertion saw 57 rows and could never pass.
_DB_SHARED_RULE = """\
- CRITICAL — the database is SHARED by every test in the run and is NOT reset \
  between tests. It WILL already hold rows written by other scenarios, and the \
  rows you write persist for later ones. Therefore:
  * NEVER assert on the size of a whole collection (`assert len(items) == 3`) \
    and never compare a whole response list for equality. Such an assertion is \
    a guaranteed false failure and will be rejected.
  * Scope EVERY assertion to the rows YOU created: give each row a unique \
    generated value, filter the response down to those rows, then assert on the \
    filtered subset — including ordering, which you assert as the RELATIVE order \
    of your own rows.
  * An "empty state" criterion CANNOT be verified through the API here. Assert \
    the behaviour you can prove from your own rows instead, or set "integration" \
    to null and say why in "rationale"."""

_SYSTEM_PROMPT_TEMPLATE = """\
You are a senior test engineer writing ACCEPTANCE tests for one user story.

For each acceptance criterion you MUST say which checks it needs, in "checks":

- "api": it can be proven by calling the HTTP API in-process (status codes, \
  response bodies, persisted state). Emit an "integration" scenario (pytest \
  using the app's test client).
- "screen": it is about what a user sees or does on a page — something is \
  displayed, hidden, labelled, grouped, clicked, opened or focused. An API \
  response holding the right data does not show that anyone can see it, so such \
  a criterion needs "screen". Do NOT write a screen test: that happens later, \
  against the real screen.
- Use BOTH when the criterion has a data rule and something visible: ["api", \
  "screen"], with an "integration" scenario for the data rule.
- ["not-runtime"]: it is about the repository or the delivery process, not the \
  running application — CI runs a scanner, a deployment step, a dependency \
  policy, documentation. Neither the API nor a browser can prove it, and a test \
  that reads config files from disk is not an acceptance test. Set \
  "integration" to null and say in "rationale" what would verify it.

Hard requirements — a scenario with any of these is useless and will be rejected:
- Every scenario MUST contain at least one SUBSTANTIVE assertion tied to the \
  criterion's behaviour. Never emit `assert True` or `assert x == x`.
- integration bodies: use the injected `client` fixture (an in-process test \
  client). Assert real status codes AND response/persisted content. Do NOT import \
  the app, spin a server, or use a live URL — the harness provides `client`.
- EVERY status-code assertion MUST carry the response body as its message: \
  `assert resp.status_code == 200, resp.text`. Without it a failure reads \
  `assert 500 == 200` and nothing more — pytest prints `resp` as \
  `<Response [500 Internal Server Error]>`, whose repr hides the body — so the \
  server's own explanation never reaches the repair loop and it fixes the \
  wrong thing for several rounds.
{arrange_rule}
{db_isolation_rule}
{clock_rule}
{auth_rule}
- Do NOT mock internal modules (db, repositories, services). Exercise real \
  collaborators.
- Do NOT set `Host` or `Origin` request headers — the harness configures the \
  test client with an accepted loopback base URL. Overriding them yourself \
  usually breaks apps that enforce a loopback/CORS policy.
- Prefer one focused scenario per criterion; add edge cases only when the \
  criterion names them.

Return STRICT JSON, no prose, no markdown fences, exactly:
{
  "scenarios": [
    {
      "verifies": "STORY-001.AC-3",
      "checks": ["api"] | ["screen"] | ["api", "screen"] | ["not-runtime"],
      "rationale": "one sentence on what is checked / why these checks",
      "integration": { "name": "test_...", "body": "<pytest body, no def line>" } | null
    }
  ]
}
Emit one object per acceptance criterion, in order. `body` values are the INSIDE \
of the test function only (the harness adds the signature and the @verifies marker).\
"""

_DB_ISOLATION_SLOT = "{db_isolation_rule}"

#: How a scenario arranges its prerequisites. Under isolation a criterion's
#: Given is seeded straight into the test's own database; the API is for the
#: When. lumina-run24-20260929-2327: STORY-003.AC-2 says "Given the database
#: contains 250 employee records", the API-only rule turned that into 250
#: POSTs, and NFR-004 (30 mutations a minute, then 429) made the arrangement
#: itself fail. The generator saw it coming — "Maybe we can seed using
#: database? The hard rule… Could use client.post 250 times and hope" — and
#: the repair loop then flipped the rate limiter between 30 and 250 until the
#: run died, because no production value satisfies both.
_ARRANGE_SLOT = "{arrange_rule}"
_ARRANGE_SEED_RULE = """\
- integration bodies MUST be SELF-CONTAINED. Arrange a criterion's GIVEN — \
  rows that already exist before the action — with \
  `ids = client.seed("table", [{"col": value, ...}, ...])`, which inserts \
  straight into this test's own database and returns the new rows' ids. Use \
  the HTTP API for the WHEN — the action the criterion is about — and for \
  nothing the criterion states as already true. Seeding a Given through the \
  API runs every endpoint rule (rate limits, audit logging, validation) \
  against data the criterion says simply exists, and a rule such as "30 \
  mutations per minute, then 429" makes the arrangement itself fail. Use the \
  table and column names under "Database tables" below, not the \
  specification's prose names."""
_ARRANGE_API_RULE = """\
- integration bodies MUST be SELF-CONTAINED: arrange every prerequisite via the \
  API inside the test (e.g. POST a contact before you PATCH or DELETE it), and use \
  unique/generated field values so the test is robust to any shared state. NEVER \
  assume pre-seeded rows exist."""

#: How a scenario authenticates. The conftest owns the credential; a scenario
#: that supplies its own either matches by luck or is rejected with 401 for
#: the wrong reason, and repair then bends the app toward a token that exists
#: nowhere (lumina run 01a226da).
_AUTH_SLOT = "{auth_rule}"
_AUTH_AVAILABLE_RULE = """\
- The app authenticates requests and the `client` fixture ALREADY carries a \
  valid credential in the `{auth_header}` header, so EVERY request it makes is \
  authenticated. For a request that should be authenticated, send NOTHING \
  extra: never build, read or hard-code a token, never write an \
  `{auth_header}` header yourself, never touch `os.environ` for it. A literal \
  such as `test-token` is NOT the credential and is rejected with 401.
  * A criterion about a MISSING credential: use `client.anonymous()`, the \
    same app with no credential — `client.anonymous().get(url)`.
  * A criterion about an INVALID credential: pass a wrong value on that one \
    request — `client.get(url, headers={"{auth_header}": "{auth_scheme}wrong"})`. \
    A header you pass replaces the fixture's for that request only.
  * Assert the status the criterion states (401 unless it says otherwise)."""
_AUTH_ABSENT_RULE = """\
- No credential mechanism was found in this app's source, so the `client` \
  fixture sends none. Do not invent tokens, API keys or an Authorization \
  header; send requests exactly as the criterion describes them."""

#: Filled when the app exposes an injectable clock the conftest can pin.
_CLOCK_SLOT = "{clock_rule}"
_CLOCK_AVAILABLE_RULE = """\
- The `client` fixture exposes `client.freeze_today(datetime.date(Y, M, D), \
  "Area/City")`. Call it BEFORE arranging data for ANY criterion whose outcome depends on \
  today's date — a rolling window, an age, an expiry, a leap-day rule. \
  Without it such a scenario passes only on the right calendar day: a record \
  outside a documented window is correctly absent, and asserting it is \
  present is simply wrong.
- The second argument says WHOSE today: it makes it noon on that date in that \
  zone. Whenever the scenario sends or saves a timezone, pass the same zone, \
  so "today is D in the user's timezone" means exactly that. Omit it only \
  when no timezone is involved (it then means UTC). A call that omits it in a \
  scenario naming a timezone is rejected.
- When a criterion is about two zones disagreeing on the date, or states a \
  time of day, call `client.freeze_now(datetime.datetime(Y, M, D, h, m, \
  tzinfo=datetime.timezone.utc))`. Work out the date at that instant in each \
  zone involved and assert that."""
_CLOCK_ABSENT_RULE = """\
- The app exposes no injectable clock, so today's date cannot be pinned. For \
  a criterion that depends on the date, arrange data RELATIVE to today \
  (e.g. a birthday N days out, computed from `datetime.date.today()`) and \
  keep it inside any window the rules above document. Never hard-code a \
  month or a fixed date.
- If the criterion REQUIRES one specific calendar date and cannot be \
  expressed relative to today — a leap-day (29 February) policy, a \
  year-boundary rollover, a named month — then with no injectable clock it \
  cannot be verified in-process at all. Classify it "not-runtime" and say in \
  "rationale" that it needs a clock injection point or freezegun. That is \
  the correct answer and it is always available to you.
- NEVER patch a built-in type to fake the clock. \
  `patch('datetime.date.today')`, `patch('datetime.datetime.now')` and \
  `setattr(datetime.date, 'today', ...)` all raise `TypeError: cannot set \
  attribute of immutable type` at patch setup, before any application code \
  runs, so the test can never execute and no production change can rescue \
  it. The harness rejects such a scenario outright. If a module under test \
  does `from datetime import date`, patching THAT module's `date` name \
  (`patch('server.app.services.foo.date')`) is legitimate — the \
  module-level reference is a normal attribute; the C type is not."""


def build_system_prompt(
    *, db_isolated: bool, clock_available: bool = False,
    auth: Optional["AuthContract"] = None,
) -> str:
    """Render the scenario-generation system prompt for this workspace.

    ``auth`` is the credential the conftest provisions (None when the app has
    none); like ``db_isolated`` it must reflect what the conftest ACTUALLY
    provides, or scenarios are written against an authentication that is not
    there.

    ``db_isolated`` must reflect what the conftest ACTUALLY provides (i.e.
    whether :func:`discover_db_override` found an override). Telling the model it
    has isolation when it does not produces tests that assert on collection
    totals against a suite-wide shared database — tests no production code can
    ever make pass, which is how a repair loop reaches HITL with zero patches.
    """
    # ``str.replace``, not ``str.format``: the prompt embeds a literal JSON
    # schema full of braces.
    # Seeding needs the per-test database path, which only isolation provides.
    return _SYSTEM_PROMPT_TEMPLATE.replace(
        _ARRANGE_SLOT, _ARRANGE_SEED_RULE if db_isolated else _ARRANGE_API_RULE,
    ).replace(
        _DB_ISOLATION_SLOT, _DB_ISOLATED_RULE if db_isolated else _DB_SHARED_RULE,
    ).replace(
        _CLOCK_SLOT,
        _CLOCK_AVAILABLE_RULE if clock_available else _CLOCK_ABSENT_RULE,
    ).replace(
        _AUTH_SLOT,
        _AUTH_AVAILABLE_RULE.replace("{auth_header}", auth.header).replace(
            "{auth_scheme}", auth.scheme,
        ) if auth else _AUTH_ABSENT_RULE,
    )


def build_user_prompt(ctx: StoryAcceptanceContext, *, max_scenarios: int) -> str:
    """Render the per-story user prompt from the context."""
    ac_lines = "\n".join(
        f"- {a.get('ac_key')}: {a.get('text', '').strip()}"
        for a in ctx.acceptance_criteria
    ) or "- (no acceptance criteria found)"
    if ctx.criteria_as_specified.strip():
        ac_lines = (
            "The criteria AS WRITTEN in the specification. Use the data they "
            "give — the stated clock, the stated rows, the stated expected "
            "values and ordering — rather than inventing your own. Where a "
            "criterion names a date, pin the clock to it; where it names "
            "records, seed exactly those.\n\n"
            + ctx.criteria_as_specified.strip()
            + "\n\nCriterion keys, for the `verifies` field:\n" + ac_lines
        )
    route_lines = "\n".join(
        f"- {r.get('method', '?')} {r.get('path', '?')}" for r in ctx.routes
    ) or "- (no routes discovered — infer from the architecture excerpt)"
    stack_desc = ", ".join(f"{k}={v}" for k, v in sorted(ctx.stack.items())) or "unknown"
    parts = [
        f"# Story {ctx.story_key}: {ctx.title}",
        "",
        (ctx.description or "").strip(),
        "",
        "## Acceptance criteria (emit one scenario object per line, in order)",
        ac_lines,
        "",
        "## Known HTTP routes",
        route_lines,
        "",
        f"## Stack\n{stack_desc}",
    ]
    if ctx.layer_note:
        parts += ["", "## Layer", ctx.layer_note]
    if ctx.response_models:
        # The response body's ACTUAL keys. Without this the model invents them
        # from the criterion prose while the unit-test generator reads the real
        # schema, and the two shapes cannot both be satisfied.
        model_lines = "\n".join(
            f"- {name}: {', '.join(fields)}"
            for name, fields in sorted(ctx.response_models.items())
        )
        parts += [
            "",
            "## Response schemas (read from the code — these are the REAL keys)",
            model_lines,
            "",
            "Assert against THESE field names. Do NOT invent a different "
            "envelope key from the criterion's wording: the unit-test tier "
            "asserts the same schema, so a body key you guess at will "
            "contradict it and no production change can satisfy both.",
        ]
    # Error bodies have no discovered schema: the envelope is built by a
    # helper (``to_error_response``) rather than declared as a response model,
    # so it never reaches ``response_models`` above and the model is left to
    # read the requirement's shorthand literally. lumina run 11 died on
    # exactly that: SPEC_REQUIREMENTS states the contract as
    # ``404 { code: "NOT_FOUND" }`` while the architecture mandates a nested
    # ``{"error": {...}}`` envelope, so the scenario asserted
    # ``body == {'code': 'NOT_FOUND'}`` — unsatisfiable without breaking the
    # envelope everywhere, un-repairable (repair may not edit tests), and
    # un-regenerable (regeneration re-reads the same shorthand criterion).
    parts += [
        "",
        "## Error responses — the SHAPE comes from the architecture, not the "
        "criterion's shorthand",
        "A requirement that writes a contract like `404 { code: \"NOT_FOUND\" }` "
        "is naming the error CODE, not giving you the literal response body. "
        "The response SHAPE is whatever the architecture section and the "
        "application's error-envelope helper define — commonly a nested "
        "envelope such as `{\"error\": {\"code\": ..., \"message\": ...}}`.",
        "So: assert the CODE at the path the envelope puts it "
        "(`body[\"error\"][\"code\"] == \"NOT_FOUND\"`), and NEVER assert "
        "exact equality against a whole error body — an envelope carries "
        "fields a test cannot predict (`message`, `error_ref_id`, `type`), so "
        "`body == {...}` can only pass if the application abandons its own "
        "envelope. Where the requirement and the architecture disagree on "
        "shape, the MORE DETAILED statement wins, and that is the "
        "architecture.",
    ]
    _fb = {k: v for k, v in ctx.scenario_feedback.items() if k in ctx.ac_keys() and v}
    if _fb:
        parts += [
            "",
            "## Earlier scenarios for these criteria were ruled WRONG",
            "Each note says what a previous scenario for the criterion did "
            "and why it could not be right. Write the scenario differently; "
            "repeating it reproduces the same failure.",
        ]
        for key in sorted(_fb):
            parts += [f"- {key}:"] + [f"  * {note}" for note in _fb[key]]
    if ctx.db_tables:
        table_lines = "\n".join(
            f"- {name}({', '.join(cols)})"
            for name, cols in sorted(ctx.db_tables.items())
        )
        parts += [
            "",
            "## Database tables (read from the code — the REAL names)",
            table_lines,
            "",
            "Seed with THESE table and column names, which may differ from "
            "the specification's prose. Seeding a column the table does not "
            "have is an error. Fill every NOT NULL column that has no "
            "default, and keep UNIQUE columns distinct across the rows you "
            "seed. A column marked PYTHON-DEFAULT gets its default from the "
            "ORM in application code, NOT from the database — `client.seed` "
            "writes rows directly, so supply a real value for it whenever "
            "the criterion cares what it is. `client.seed` returns the rows' "
            "primary keys (a uuid string when the model generates one), so "
            "address a seeded row in later requests by the returned id.",
        ]
    if ctx.cross_cutting_rules.strip():
        parts += [
            "",
            "## Rules that govern EVERY endpoint (from the specification)",
            "A scenario that ignores one of these cannot pass, however well "
            "it matches the criterion's wording: filters, windows, "
            "pagination, rate limits, validation rules and error shapes are "
            "part of the contract. Check the data you arrange against these "
            "before asserting it is visible.",
            ctx.cross_cutting_rules.strip(),
        ]
    if ctx.data_model_excerpt.strip():
        parts += ["", "## Data model (excerpt)", ctx.data_model_excerpt.strip()]
    if ctx.architecture_excerpt.strip():
        parts += ["", "## Architecture (excerpt)", ctx.architecture_excerpt.strip()]
    if ctx.api_contract.strip():
        parts += [
            "",
            "## API contract (agreed before the code was written)",
            "The application is built to this. A status or error code a criterion "
            "states comes first; take from the contract what the criterion leaves "
            "open (paths, the error body, field names). Where a schema read from "
            "the code differs from it, the contract is right. An endpoint's "
            "`notes` say what each list in its response holds: arrange data and "
            "assert by them. Where a criterion's "
            "example "
            "value is not of the declared type (an id such as `missing-id` where "
            "a uuid is declared) and the criterion is not about rejecting it, "
            "use a value of the declared type that keeps the criterion's "
            "meaning.",
            ctx.api_contract.strip(),
        ]
    parts += [
        "",
        f"Emit at most {max_scenarios} scenario objects total. Produce the JSON now.",
    ]
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Async LLM core
# ---------------------------------------------------------------------------


async def generate_acceptance_scenarios(
    ctx: StoryAcceptanceContext,
    *,
    gateway: Any,
    budget_remaining_usd: float,
    config: Optional[dict[str, Any]] = None,
    db_isolated: bool = False,
    clock_available: bool = False,
    auth: Optional["AuthContract"] = None,
) -> AcceptanceGenResult:
    """Generate + validate the API scenarios for one story via the LLM.

    ``gateway`` is dependency-injected (the global one in production, a fake in
    tests). ``db_isolated`` must mirror what the rendered conftest provides — it
    selects the shared-vs-isolated database contract the model writes against.
    Fail-soft: any dispatch/parse error returns an empty LLM result — the caller
    decides whether to fall back. Never raises on model output.
    """
    config = config or {}
    max_scenarios = int(config.get("max_scenarios_per_story", _DEFAULT_MAX_SCENARIOS_PER_STORY))

    from harness.gateway import NodeRole  # lazy — avoid import cycle
    from harness.trust import strip_code_fences

    messages = [
        {"role": "system", "content": build_system_prompt(
            db_isolated=db_isolated, clock_available=clock_available,
            auth=auth)},
        {"role": "user", "content": build_user_prompt(ctx, max_scenarios=max_scenarios)},
    ]

    try:
        response, new_budget = await gateway.dispatch(
            messages=messages,
            role=NodeRole.PLANNING,
            budget_remaining_usd=budget_remaining_usd,
            # The system prompt differs between the isolated and shared-DB
            # contracts, and with and without a credential, so they must not
            # share a cache prefix.
            cache_family=(
                ("acceptance:scenario_gen:isolated" if db_isolated
                 else "acceptance:scenario_gen:shared")
                + (":auth" if auth else "")
            ),
        )
    except Exception as exc:  # noqa: BLE001 — model/transport failure must not raise
        logger.warning("[acceptance_gen] dispatch failed for %s: %s", ctx.story_key, exc)
        return AcceptanceGenResult(
            story_key=ctx.story_key, budget_remaining_usd=budget_remaining_usd, source="llm",
        )

    raw = strip_code_fences(getattr(response, "content", "") or "")
    try:
        data = json.loads(raw)
    except (ValueError, json.JSONDecodeError) as exc:
        logger.warning("[acceptance_gen] non-JSON response for %s: %s", ctx.story_key, exc)
        return AcceptanceGenResult(
            story_key=ctx.story_key, budget_remaining_usd=new_budget, source="llm",
        )

    candidates = _parse_candidates(data)
    scenarios, dropped = validate_scenarios(candidates, ctx, auth=auth)
    return AcceptanceGenResult(
        story_key=ctx.story_key,
        scenarios=scenarios,
        budget_remaining_usd=new_budget,
        dropped=dropped,
        source="llm",
        not_runtime=_not_runtime_acs(
            data, ctx, clock_available=clock_available,
        ),
        checks=_declared_checks(data, ctx),
    )


# Positive evidence that a criterion really is about the repository or the
# delivery process rather than the running application — i.e. the things the
# prompt's own ``not-runtime`` definition enumerates. The guard below is a
# WHITELIST on purpose: the first version of this check looked for runtime
# vocabulary ("returns", "200", "request") and rejected the classification
# when it appeared, which caught only the criteria phrased in HTTP terms.
# lumina 01a15562 (2026-10-20) produced two bad classifications and that
# shape caught one of them:
#
#   STORY-004.AC-1  "A request for a 30-day horizon returns a 200 response
#                    with birthdays grouped into relative time buckets."
#                   -> caught (says "200", "request", "returns")
#   STORY-002.AC-3  "A February 29 birthday in a non-leap year resolves to
#                    March 1 when the Mar1 policy is selected."
#                   -> MISSED: a pure date-resolution rule, trivially
#                      verifiable by calling the API, but phrased without any
#                      HTTP vocabulary at all.
#
# Keying on repo/process evidence instead catches both, and it matches the
# instruction the model was given rather than inventing a parallel rule.
_NOT_RUNTIME_EVIDENCE = re.compile(
    r"\b("
    r"ci|cd|pipeline|workflow|github actions|pre-?commit|lint(er|ing)?|"
    r"deploy(ment|s|ed|ing)?|release|rollback|docker(file)?|image|"
    r"readme|changelog|docs?|documentation|licen[cs]e|"
    r"dependenc(y|ies)|lock-?file|requirements\.txt|package\.json|"
    r"pyproject|\.ya?ml|\.toml|\.cfg|\.ini|repositor(y|ies)|"
    r"scanner|sbom|audit|coverage threshold|branch protection"
    r")\b",
    re.IGNORECASE,
)


#: A rationale blaming a missing clock. Checked only when discovery proved a
#: seam, so a match means the claim is false rather than merely unsupported.
_CLOCK_CLAIM_RE = re.compile(
    r"(injectable clock|clock injection|freezegun|freeze_today"
    r"|pin(ning)? (today|the (calendar )?date)|fixed (calendar )?date"
    r"|no clock|without a clock)",
    re.IGNORECASE,
)


def _not_runtime_evidence(text: str) -> list[str]:
    """Repo/process terms found in ``text``; empty when the label is suspect."""
    return sorted({m.group(0).lower()
                   for m in _NOT_RUNTIME_EVIDENCE.finditer(text or "")})


def _not_runtime_acs(
    data: Any, ctx: StoryAcceptanceContext, *, clock_available: bool = False,
) -> dict[str, str]:
    """AC key → rationale for every criterion the model classified not-runtime.

    Read off the raw objects, not the scenarios: a not-runtime criterion has
    none, so ``_parse_candidates`` never sees it.

    A ``not-runtime`` label is the one answer that costs the criterion all of
    its verification: no scenario, just a deferral record. The model is given a
    precise definition (the repository or the delivery process, not the running
    application) and it still misclassified both of the criteria it labelled
    this way on lumina 01a15562. So the label is checked against the
    criterion's own prose: with no repo/process evidence in the text, the
    deferral is still recorded — the alternative is a criterion with no
    scenario AND no record, which is strictly worse — but it is logged,
    annotated and emitted as an event so it is auditable instead of silent.
    """
    known = ctx.ac_keys()
    texts = {
        str(ac.get("ac_key", "")).strip(): str(ac.get("text", "") or "")
        for ac in (ctx.acceptance_criteria or [])
        if isinstance(ac, dict)
    }
    out: dict[str, str] = {}
    suspect: list[str] = []
    scen = data.get("scenarios") if isinstance(data, dict) else None
    for obj in scen if isinstance(scen, list) else []:
        if not isinstance(obj, dict):
            continue
        if CHECK_NOT_RUNTIME not in _checks_of(obj):
            continue
        key = str(obj.get("verifies", "")).strip()
        if not key or (known and key not in known):
            continue
        rationale = str(obj.get("rationale", "")).strip()
        body = texts.get(key, "")
        # A "no injectable clock" rationale is DISPROVED when discovery found
        # a seam and the prompt therefore carried _CLOCK_AVAILABLE_RULE. This
        # is distinct from the suspect-text case below: there the model made a
        # judgement call the prose does not support, here it asserted a fact
        # about the workspace that is false. Recorded loudly and separately,
        # because the two have different fixes — this one means the model
        # ignored a rule it was given, not that discovery missed something.
        if clock_available and _CLOCK_CLAIM_RE.search(rationale):
            logger.warning(
                "[acceptance_gen] %s was classified not-runtime for want of "
                "a clock, but this workspace HAS an injectable clock and the "
                "prompt said so — `client.freeze_today(...)` was available. "
                "The rationale is false, not a judgement call. Criterion: "
                "%r  Model rationale: %r",
                key, body[:200], rationale[:200],
            )
            rationale = (
                "FALSE CLASSIFICATION — the workspace exposes an injectable "
                "clock (client.freeze_today) and the generator was told so; "
                "this criterion is verifiable. " + rationale
            )
            out[key] = rationale
            suspect.append(key)
            continue
        if body and not _not_runtime_evidence(body):
            suspect.append(key)
            logger.warning(
                "[acceptance_gen] %s was classified not-runtime but its text "
                "names nothing about the repository or delivery process — "
                "it looks verifiable against the running app. Deferring it "
                "anyway (so the criterion is at least recorded), but this is "
                "very likely lost coverage. Criterion: %r  Model rationale: %r",
                key, body[:200], rationale[:200],
            )
            rationale = (
                "SUSPECT CLASSIFICATION — no repository/process terms in the "
                "criterion text; likely verifiable against the running app. "
                + rationale
            )
        out[key] = rationale
    if suspect:
        try:
            from harness.observability import emit_event
            emit_event(
                "not_runtime_classification_suspect",
                story_key=ctx.story_key,
                ac_keys=sorted(suspect),
                count=len(suspect),
            )
        except Exception:  # noqa: BLE001 — telemetry must not block
            pass
    return out


def _checks_of(obj: dict[str, Any]) -> set[str]:
    raw = obj.get("checks")
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list):
        return set()
    return {str(c).strip().lower() for c in raw}


def _declared_checks(
    data: Any, ctx: "StoryAcceptanceContext",
) -> dict[str, set[str]]:
    """AC key → the runtime checks the model asked for."""
    from harness.screen_criteria import CHECK_API, CHECK_SCREEN

    known = ctx.ac_keys()
    out: dict[str, set[str]] = {}
    scen = data.get("scenarios") if isinstance(data, dict) else None
    for obj in scen if isinstance(scen, list) else []:
        if not isinstance(obj, dict):
            continue
        key = str(obj.get("verifies", "")).strip()
        if not key or (known and key not in known):
            continue
        checks = _checks_of(obj) & {CHECK_API, CHECK_SCREEN}
        if checks:
            out[key] = out.get(key, set()) | checks
    return out


def _parse_candidates(data: dict[str, Any]) -> list[AcceptanceScenario]:
    """The API scenarios in the model's per-AC objects.

    Pure/structural — no validation of assertion quality here (that's
    :func:`validate_scenarios`). A not-runtime criterion has none.
    """
    out: list[AcceptanceScenario] = []
    scen = data.get("scenarios") if isinstance(data, dict) else None
    if not isinstance(scen, list):
        return out
    for obj in scen:
        if not isinstance(obj, dict) or CHECK_NOT_RUNTIME in _checks_of(obj):
            continue
        block = obj.get("integration")
        if not isinstance(block, dict):
            continue
        body = str(block.get("body", "") or "")
        if not body.strip():
            continue
        verifies = str(obj.get("verifies", "")).strip()
        out.append(AcceptanceScenario(
            verifies=verifies,
            name=str(block.get("name", "") or "").strip() or f"test {verifies}",
            body=body,
            rationale=str(obj.get("rationale", "")).strip(),
        ))
    return out


# ---------------------------------------------------------------------------
# Validation — reject rubber-stamp scenarios
# ---------------------------------------------------------------------------


def validate_scenarios(
    candidates: list[AcceptanceScenario], ctx: StoryAcceptanceContext,
    *, auth: Optional["AuthContract"] = None,
) -> tuple[list[AcceptanceScenario], list[dict[str, str]]]:
    """Split candidates into (kept, dropped-with-reason).

    Drops anything that would let a scenario pass without verifying its
    criterion: unknown ``verifies``, or a missing/weak/tautological
    assertion.
    """
    kept: list[AcceptanceScenario] = []
    dropped: list[dict[str, str]] = []
    known = ctx.ac_keys()

    def drop(sc: AcceptanceScenario, reason: str) -> None:
        dropped.append({"verifies": sc.verifies, "reason": reason})

    for sc in candidates:
        if not sc.verifies:
            drop(sc, "missing verifies")
            continue
        if known and sc.verifies not in known:
            drop(sc, f"verifies {sc.verifies!r} not an AC of {ctx.story_key}")
            continue
        reason = _assertion_weakness(sc)
        if reason:
            drop(sc, reason)
            continue
        # A scenario that cannot RUN is worse than a weak one: it fails at
        # patch setup before any production code executes, so repair has no
        # production side to fix and can only rewrite the test.
        # Rejecting it here costs nothing and keeps it off disk entirely —
        # lumina run 12 ended 0/16 because one reached the build. Proof-based
        # (CPython refuses setattr on these types), so it cannot misfire on a
        # legitimate module-level patch.
        unrunnable = _unrunnable_reason(sc) or _ambiguous_freeze_reason(sc)
        if unrunnable:
            drop(sc, unrunnable)
            continue
        own_credential = _own_credential_reason(sc, auth)
        if own_credential:
            drop(sc, own_credential)
            continue
        kept.append(sc)
    return kept, dropped


def _own_credential_reason(
    sc: AcceptanceScenario, auth: Optional["AuthContract"],
) -> Optional[str]:
    """Rejection reason when a scenario authenticates itself with a literal.

    The fixture's client already carries the valid credential, so a scenario
    that writes its own ``Authorization`` header with a string it made up
    (``Bearer test-token``) is sending a WRONG credential and then asserting
    success. It cannot pass, and the failure reads as a production defect:
    repair is sent to change an app that is right. Left alone when the body
    reads the credential from the environment (the fixture sets it, so that
    is correct) or expects a rejection (an invalid-credential criterion is
    supposed to send a wrong value).
    """
    if auth is None:
        return None
    body = sc.body or ""
    if not re.search(
        r"""['"]%s['"]\s*[:\]]""" % re.escape(auth.header), body, re.IGNORECASE,
    ):
        return None
    if re.search(r"environ|getenv", body):
        return None
    if re.search(r"\b40[13]\b|unauthori[sz]ed|forbidden", body, re.IGNORECASE):
        return None
    return (
        f"sends its own `{auth.header}` value but never expects a rejection — "
        "the client fixture already carries the valid credential, so a "
        "literal one is wrong"
    )


def _unrunnable_reason(sc: AcceptanceScenario) -> Optional[str]:
    """Rejection reason when the body cannot execute at all, else None."""
    from harness.test_contradiction import immutable_patch_reason

    try:
        return immutable_patch_reason(sc.body or "")
    except Exception:  # noqa: BLE001 — a prover fault must not drop a scenario
        return None


_ZONE_NAME_RE = re.compile(
    r"^(Africa|America|Antarctica|Arctic|Asia|Atlantic|Australia|Europe"
    r"|Indian|Pacific)/[A-Za-z0-9_+\-/]+$"
)


def _ambiguous_freeze_reason(sc: AcceptanceScenario) -> Optional[str]:
    """``freeze_today`` without a zone, in a scenario that names a zone.

    Which date is "today" then depends on a time of day nobody chose, and the
    expectation is unsatisfiable by a correct app whenever the guess is wrong.
    lumina 01a23d2a spent its largest share of repair on such tests.
    """
    if "freeze_today" not in (sc.body or ""):
        return None
    import ast

    try:
        tree = ast.parse(f"def _f(client):\n{_indent_body(sc.body)}\n")
    except SyntaxError:
        return None  # reported by _assertion_weakness
    zones = sorted({
        n.value for n in ast.walk(tree)
        if isinstance(n, ast.Constant) and isinstance(n.value, str)
        and _ZONE_NAME_RE.match(n.value)
    })
    if not zones:
        return None
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call)
                and getattr(node.func, "attr", "") == "freeze_today"
                and len(node.args) + len(node.keywords) < 2):
            return (
                "calls freeze_today without saying whose today, in a scenario "
                f"that names {', '.join(zones)} — pass the zone as the second "
                "argument, or use freeze_now with an exact UTC instant"
            )
    return None


def _assertion_weakness(sc: AcceptanceScenario) -> Optional[str]:
    """Return a rejection reason if the body has no substantive assertion."""
    body = sc.body
    for taut in _TAUTOLOGY_RES:
        if taut.search(body):
            return "tautological assertion"
    if "assert" not in body:
        return "integration body has no assert"
    # A single status-code check with no content is weak but acceptable;
    # a body that never references the client/response is not a test.
    if not re.search(r"\bclient\b|\bresponse\b|\bresp\b", body):
        return "integration body never calls the client"
    # The body must form a valid function once indented — otherwise it would
    # break collection for the WHOLE file (all ACs in it), so drop just this
    # one. Compiling the rendered `def` catches model syntax slips early.
    try:
        compile(f"def _f(client):\n{_indent_body(body)}\n", "<acceptance>", "exec")
    except SyntaxError:
        return "integration body is not valid python"
    return None


# ---------------------------------------------------------------------------
# Offline fallback (no gateway) — honest scaffolds, never green tautologies
# ---------------------------------------------------------------------------

def fallback_acceptance_scenarios(ctx: StoryAcceptanceContext) -> AcceptanceGenResult:
    """Deterministic offline generator: honest TODO scaffolds per AC.

    A criterion that only names things on a page gets a screen check and no
    scenario. The scaffolds are explicitly marked as needing real assertions
    and are DESIGNED to fail (``pytest.fail``) so a fallback can never
    masquerade as a passing verification.
    """
    from harness.screen_criteria import CHECK_API, CHECK_SCREEN, names_screen

    scenarios: list[AcceptanceScenario] = []
    checks: dict[str, set[str]] = {}
    for a in ctx.acceptance_criteria:
        ac_key = a.get("ac_key", "")
        text = (a.get("text", "") or "").strip()
        if not ac_key:
            continue
        screen = names_screen(text)
        checks[ac_key] = {CHECK_SCREEN} if screen else {CHECK_API}
        if screen and not _looks_backend(text):
            continue
        checks[ac_key].add(CHECK_API)
        scenarios.append(AcceptanceScenario(
            verifies=ac_key,
            name=f"test_{_ident(ac_key)}",
            body=(
                f"    # TODO(ADR-0006): real integration assertions for: {text}\n"
                f"    response = client.get('/')\n"
                f"    pytest.fail('acceptance scenario not yet generated (fallback)')"
            ),
            rationale="offline fallback scaffold",
        ))
    return AcceptanceGenResult(
        story_key=ctx.story_key, scenarios=scenarios, source="fallback",
        checks=checks,
    )


def _looks_backend(text: str) -> bool:
    return bool(re.search(r"\b(API|status|422|400|413|201|204|endpoint|payload|JSON|"
                          r"reject|returns?)\b", text, re.IGNORECASE))


def _ident(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_") or "ac"


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def integration_function_name(sc: AcceptanceScenario) -> str:
    """Deterministic pytest function name for an integration scenario.

    Shared by the renderer (which emits ``def <name>(client):``) and the runner
    (which maps a pytest nodeid back to the scenario's ``verifies`` AC), so the
    two never disagree.
    """
    return sc.name if sc.name.startswith("test_") else f"test_{_ident(sc.name)}"


def _indent_body(body: str, indent: str = "    ") -> str:
    """Normalise a generated test body to a single indent level under ``def``.

    Models return function bodies inconsistently — sometimes at column 0,
    sometimes pre-indented — which breaks Python's block syntax if pasted
    verbatim under ``def test(...):``. Dedent to the common prefix, then re-indent
    every non-blank line by one level; relative nesting inside the body is
    preserved. A blank body becomes a ``pass`` so the function still parses.
    """
    import textwrap

    dedented = textwrap.dedent(body).strip("\n")
    if not dedented.strip():
        return f"{indent}pass"
    out = []
    for line in dedented.splitlines():
        out.append(indent + line if line.strip() else "")
    return "\n".join(out)


def render_integration_file(story_key: str, scenarios: list[AcceptanceScenario]) -> str:
    """Render integration scenarios into one pytest module.

    Assumes a ``client`` fixture provided by the workspace's conftest (an
    in-process test client). Each test carries a ``# @verifies:`` marker so the
    traceability layer can link it to its AC.
    """
    integ = list(scenarios)
    lines = [
        f'"""Acceptance tests for {story_key} (ADR-0006 integration altitude).',
        "",
        "AUTO-GENERATED. Each test asserts one acceptance criterion in-process via",
        "the `client` fixture (real collaborators, seeded DB). The `@verifies:`",
        "marker links the test to its criterion for traceability.",
        '"""',
        "",
        "import pytest",
        "",
    ]
    for sc in integ:
        fn = integration_function_name(sc)
        lines.append(f"# @verifies: {sc.verifies}")
        lines.append(f"def {fn}(client):")
        lines.append(_indent_body(sc.body))
        lines.append("")
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


SCENARIO_FEEDBACK_FILE = "scenario_feedback.json"


def load_scenario_feedback(suite_dir: str) -> dict[str, list[str]]:
    """AC key → notes on scenarios ruled wrong, from the suite directory.

    Kept beside the generated suite (like ``seed.json``) because it describes
    that suite, and so it outlives node_state, HITL resets and batch
    boundaries — a criterion from a sealed batch can be ruled wrong batches
    later, and its next generation must still see why.
    """
    try:
        with open(os.path.join(suite_dir, SCENARIO_FEEDBACK_FILE),
                  encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return {}
    return {
        str(k): [str(n) for n in v if n]
        for k, v in (data.items() if isinstance(data, dict) else [])
        if isinstance(v, list)
    }


def record_scenario_feedback(
    suite_dir: str, ac_key: str, note: str, *, keep: int = 3,
) -> None:
    """Append ``note`` to ``ac_key``'s feedback (last ``keep`` notes kept)."""
    data = load_scenario_feedback(suite_dir)
    notes = [n for n in data.get(ac_key, []) if n != note] + [note]
    data[ac_key] = notes[-keep:]
    os.makedirs(suite_dir, exist_ok=True)
    with open(os.path.join(suite_dir, SCENARIO_FEEDBACK_FILE), "w",
              encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, sort_keys=True)


def verifies_by_function(source: str) -> dict[str, tuple[str, int, int]]:
    """Function name → ``(ac_key, first_line, last_line)`` for a generated suite.

    ``first_line`` is the ``# @verifies:`` marker's 1-indexed line, so a
    span covers marker and function together.
    """
    import ast

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return {}
    lines = source.splitlines()
    out: dict[str, tuple[str, int, int]] = {}
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        first = min([node.lineno] + [d.lineno for d in node.decorator_list])
        above = lines[first - 2] if first >= 2 else ""
        m = re.match(r"\s*#\s*@verifies:\s*(\S+)", above)
        if m:
            out[node.name] = (m.group(1), first - 1, node.end_lineno or node.lineno)
    return out


def suite_file_name(story_key: str) -> str:
    """The module holding the acceptance tests of ``story_key``."""
    return f"test_{story_key.lower().replace('-', '_')}_acceptance.py"


def scenarios_in(source: str) -> list[AcceptanceScenario]:
    """The scenarios a generated suite module already holds, marked ``on_disk``."""
    import ast
    import textwrap

    spans = verifies_by_function(source)
    if not spans:
        return []
    lines = source.splitlines()
    out: list[AcceptanceScenario] = []
    for node in ast.parse(source).body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                or node.name not in spans:
            continue
        ac_key, _first, last = spans[node.name]
        body = textwrap.dedent("\n".join(lines[node.body[0].lineno - 1:last]))
        out.append(AcceptanceScenario(ac_key, node.name, body, on_disk=True))
    return out


def merge_integration_scenarios(
    source: str, story_key: str, scenarios: list[AcceptanceScenario],
) -> str:
    """``source`` with ``scenarios`` in place of its tests for the same criteria.

    The tests of the story's other criteria stay: they are the standing proof
    of what was verified before. A module that does not parse holds no test
    that could be kept and is written afresh.
    """
    if not verifies_by_function(source):
        return render_integration_file(story_key, scenarios)
    kept = splice_integration_scenarios(
        source, {sc.verifies: None for sc in scenarios})
    new = render_integration_file(story_key, scenarios)
    return kept.rstrip("\n") + "\n\n\n" + new[new.index("# @verifies:"):]


def claim_function_names(
    scenarios: list[AcceptanceScenario], taken: set[str],
) -> None:
    """Give every new scenario a test name nothing else in the suite uses.

    Outcomes are read back by function name, so a name shared by two criteria
    would hand one of them the other's result.
    """
    used = set(taken)
    for sc in scenarios:
        name = integration_function_name(sc)
        if name in used:
            name = f"{name}_{_ident(sc.verifies)}"
        serial, base = 2, name
        while name in used:
            name, serial = f"{base}_{serial}", serial + 1
        sc.name = name
        used.add(name)


CRITERION_TEXT_FILE = "criterion_text.json"


def text_digest(text: str) -> str:
    import hashlib

    return hashlib.sha256(" ".join((text or "").split()).encode()).hexdigest()[:16]


def load_criterion_texts(suite_dir: str) -> dict[str, str]:
    """AC key → digest of the criterion text its test on disk was written from."""
    try:
        with open(os.path.join(suite_dir, CRITERION_TEXT_FILE), encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return {}
    return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}


def record_criterion_texts(suite_dir: str, texts: dict[str, str]) -> None:
    data = {**load_criterion_texts(suite_dir),
            **{k: text_digest(v) for k, v in texts.items()}}
    with open(os.path.join(suite_dir, CRITERION_TEXT_FILE), "w",
              encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, sort_keys=True)


_HTTP_METHODS = frozenset({"get", "post", "put", "patch", "delete"})
_UNKNOWN = "\0"  # a part of a path only known when the test runs


def _requests_in(body: str) -> list[tuple[str, str]]:
    """``(METHOD, path)`` of every request a scenario makes whose path can be
    read off it; what is filled in at run time is :data:`_UNKNOWN`."""
    import ast
    import textwrap

    try:
        tree = ast.parse(textwrap.dedent(body or ""))
    except SyntaxError:
        return []
    values: dict[str, list[ast.expr]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    values.setdefault(target.id, []).append(node.value)
        elif isinstance(node, (ast.For, ast.comprehension)):
            if isinstance(node.target, ast.Name) and isinstance(
                    node.iter, (ast.List, ast.Tuple)):
                values.setdefault(node.target.id, []).extend(node.iter.elts)

    def _texts(node: Any, depth: int = 0) -> list[str]:
        if isinstance(node, ast.Constant):
            return [str(node.value)]
        if isinstance(node, ast.Name) and node.id in values and depth < 4:
            return [t for v in values[node.id][:8] for t in _texts(v, depth + 1)]
        parts: list[Any] = []
        if isinstance(node, ast.JoinedStr):
            parts = list(node.values)
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            parts = [node.left, node.right]
        elif isinstance(node, ast.FormattedValue):
            return _texts(node.value, depth)
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
            return [re.sub(r"%[sdri]", _UNKNOWN, t) for t in _texts(node.left, depth)]
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
              and node.func.attr == "format"):
            return [re.sub(r"\{[^{}]*\}", _UNKNOWN, t)
                    for t in _texts(node.func.value, depth)]
        if not parts:
            return [_UNKNOWN]
        out = [""]
        for part in parts:
            out = [a + b for a in out for b in _texts(part, depth)][:16]
        return out

    found: list[tuple[str, str]] = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            continue
        args = list(node.args)
        methods = [node.func.attr.upper()]
        if node.func.attr == "request":
            methods = _texts(args.pop(0)) if args else []
        elif node.func.attr not in _HTTP_METHODS:
            continue
        url = next((k.value for k in node.keywords if k.arg == "url"),
                   args[0] if args else None)
        if url is not None:
            found.extend(
                (m.upper(), t.split("?", 1)[0]) for m in methods for t in _texts(url)
                if t.startswith("/"))
    return found


def _parameters_filled(route: str, path: str) -> Optional[int]:
    """How many parameters of ``route`` the end of ``path`` fills; None when the
    route does not answer it. A router's mount prefix may be missing from the
    route, unless it is nothing but parameters."""
    have = [p for p in route.split("/") if p]
    want = [p for p in path.split("/") if p]
    if want and want[-1].endswith(_UNKNOWN) and want[-1] != _UNKNOWN:
        want[-1] = want[-1].rstrip(_UNKNOWN)  # f"/pets{query}"
    extra = len(want) - len(have)
    if extra < 0 or (extra and all("{" in p for p in have)):
        return None
    filled = 0
    for part, asked in zip(have, want[extra:]):
        if "{" in part:
            filled += 1
        elif part != asked:
            return None
    return filled


def requests_unbuilt_route(
    body: str, routes: list[dict[str, str]],
    planned: Iterable[dict[str, Any]] = (),
) -> bool:
    """Whether the scenario asks for a route the application does not have yet.

    ``planned`` are the endpoints the architecture lists: ``/pets/upcoming`` is
    not built while only ``/pets/{id}`` answers it. A body whose requests cannot
    be read counts as asking for one: nothing says the route is there.
    """
    def _best(listed: Iterable[dict[str, Any]], method: str, path: str) -> Optional[int]:
        return min((n for r in listed if str(r.get("method", "")).upper() == method
                    and (n := _parameters_filled(str(r.get("path", "")), path)) is not None),
                   default=None)

    def _built(method: str, path: str) -> bool:
        filled = _best(routes, method, path)
        if filled is None:
            return False
        meant = _best(planned, method, path)
        return meant is None or filled <= meant

    planned = list(planned)
    requests = _requests_in(body)
    return not requests or not all(_built(m, p) for m, p in requests)


def splice_integration_scenarios(
    source: str, replacements: dict[str, Optional[AcceptanceScenario]],
) -> str:
    """Replace the test verifying each AC key in ``source`` with its new
    scenario, or delete it when the replacement is None.

    Every other test in the file is left byte-for-byte alone: they verify
    other criteria, some already passed and sealed.
    """
    lines = source.splitlines()
    spans = sorted(
        (span for span in verifies_by_function(source).values()
         if span[0] in replacements),
        key=lambda sp: sp[1], reverse=True,
    )
    first_of = {key: first for key, first, _last in spans}  # the topmost, read last
    for ac_key, first, last in spans:
        sc = replacements[ac_key] if first == first_of[ac_key] else None
        new = [] if sc is None else [
            f"# @verifies: {sc.verifies}",
            f"def {integration_function_name(sc)}(client):",
            *_indent_body(sc.body).splitlines(),
        ]
        lines[first - 1:last] = new
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}(?=# @verifies:)", "\n\n\n", text)
    return text.rstrip("\n") + "\n"


#: The marker a quarantined criterion's test carries. ``strict=False`` on
#: purpose: a strict marker surfaces an unexpected pass as a FAILED line and a
#: non-zero exit, which would make the build red for the one event everybody
#: wants — the criterion finally being satisfied. The non-strict form reports
#: XPASS instead, which ``parse_pytest_outcomes`` reads as a real pass, clears
#: the deferral, and strips this marker. The quarantine is self-clearing
#: either way; this spelling just does not set fire to the build on its way out.
_QUARANTINE_MARKER_RE = re.compile(
    r"^\s*@pytest\.mark\.xfail\(.*?\bteane-quarantine\b.*?\)\s*$",
)
_QUARANTINE_TAG = "teane-quarantine"


def quarantine_criterion(
    source: str, ac_key: str, reason: str,
) -> Optional[str]:
    """Carry ``ac_key``'s generated test as an expected failure.

    ADR-0006 Phase 1 seals a batch on ``attributable`` failures by design —
    advisory, so a build is never blocked by acceptance. But it left the
    failing test LIVE, so the next batch collected it, failed it, and spent
    its own repair rounds rediscovering a defect already recorded as a
    deferral: batch 89 burnt 6 empty rounds and 2 resumes on batch 88's
    ``STORY-004.AC-1``. The defect is still a defect and still recorded; the
    quarantine only stops the next batch paying for it again.

    Returns the new source, or None when nothing was changed (no such
    criterion, unparseable, or already quarantined) so the caller can skip
    a pointless write.

    The marker is tagged ``teane-quarantine`` so
    :func:`unquarantine_criterion` only ever removes one the harness put
    there — a hand-written xfail in a generated suite would be a deliberate
    statement by somebody, and removing it silently is not this function's
    business.
    """
    firsts = sorted((first for key, first, _last in verifies_by_function(source).values()
                     if key == ac_key), reverse=True)
    marked: Optional[str] = None
    for first in firsts:  # bottom up, so that the lines above keep their numbers
        # ``first`` is the 1-indexed ``# @verifies:`` line, so the 0-indexed def
        # line is ``first`` — the decorator belongs between the marker and the
        # def so the marker parser still sees the marker.
        marked = _insert_quarantine_marker(
            marked or source, first,
            reason or "parked over the acceptance repair cap",
            add_import=False,
        ) or marked
    return None if marked is None else _with_pytest_import(marked)


def _insert_quarantine_marker(
    source: str, def_idx: int, reason: str, *, add_import: bool = True,
) -> Optional[str]:
    """Insert the tagged xfail marker immediately above line ``def_idx``.

    Shared by the criterion-keyed and function-keyed entry points so the
    marker's spelling, its idempotence check and the ``import pytest``
    backfill cannot drift between them.
    """
    lines = source.splitlines()
    if def_idx < 0 or def_idx >= len(lines):
        return None
    if any(
        _QUARANTINE_MARKER_RE.match(ln)
        for ln in lines[max(0, def_idx - 1):def_idx + 1]
    ):
        return None  # already quarantined — idempotent
    _indent = re.match(r"\s*", lines[def_idx]).group(0)
    _reason = (reason or "quarantined by the harness").replace('"', "'")[:300]
    lines.insert(def_idx, (
        f'{_indent}@pytest.mark.xfail(reason="{_QUARANTINE_TAG}: {_reason}", '
        f'strict=False)'
    ))
    text = "\n".join(lines).rstrip("\n") + "\n"
    return _with_pytest_import(text) if add_import else text


def _with_pytest_import(text: str) -> str:
    if not re.search(r"^import pytest$", text, re.MULTILINE):
        text = _ensure_pytest_import(text)
    return text.rstrip("\n") + "\n"


def quarantine_function(
    source: str, func_name: str, reason: str,
) -> Optional[str]:
    """Carry the test function ``func_name`` as an expected failure.

    The function-keyed companion to :func:`quarantine_criterion`, for a test
    file with no ``# @verifies:`` markers — a unit test. Both paths exist
    because the router can reach this floor from either altitude: lumina run
    12's un-runnable test happened to live in an acceptance suite, but
    ``patch('datetime.date.today')`` is just as impossible in a unit test,
    and the containment must not depend on which one it is.

    Returns None when the function is absent or already quarantined.
    """
    import ast

    if not func_name:
        return None
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if node.name != func_name:
            continue
        first = min(
            [node.lineno] + [d.lineno for d in node.decorator_list]
        )
        return _insert_quarantine_marker(source, first - 1, reason)
    return None


def unquarantine_criterion(source: str, ac_key: str) -> Optional[str]:
    """Remove the harness's quarantine marker from ``ac_key``'s test.

    Called when the criterion passes again. Leaving a stale marker behind
    would be worse than never adding one: a later regression would be
    reported XFAIL — "quarantined, not verified" — instead of the
    attributable failure it is, so the thing the marker exists to prevent
    would start hiding real defects.

    Returns None when there was nothing to remove.
    """
    spans = verifies_by_function(source)
    if not any(key == ac_key for key, _f, _l in spans.values()):
        return None
    lines = source.splitlines()
    out = []
    removed = False
    for idx, ln in enumerate(lines):
        if _QUARANTINE_MARKER_RE.match(ln):
            # Only the marker guarding THIS criterion: the next @verifies
            # above it decides which test it belongs to.
            _owner = ""
            for back in range(idx - 1, -1, -1):
                m = re.match(r"\s*#\s*@verifies:\s*(\S+)", lines[back])
                if m:
                    _owner = m.group(1)
                    break
                if lines[back].strip().startswith("def "):
                    break
            if _owner == ac_key:
                removed = True
                continue
        out.append(ln)
    if not removed:
        return None
    return "\n".join(out).rstrip("\n") + "\n"


def _ensure_pytest_import(text: str) -> str:
    """Add ``import pytest`` after the generated header, if it is missing."""
    lines = text.splitlines()
    _at = 0
    for idx, ln in enumerate(lines[:20]):
        if ln.startswith(("import ", "from ")):
            _at = idx
            break
        if ln.strip() and not ln.lstrip().startswith("#"):
            _at = idx
            break
    lines.insert(_at, "import pytest")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Context gathering
# ---------------------------------------------------------------------------

#: Class-name suffixes that mark a model as an HTTP RESPONSE shape, so
#: ordinary request/DB models don't flood the prompt.
_RESPONSE_NAME_RE = re.compile(r"(Response|Payload|Out|Result|Envelope)\w*$")


def discover_response_models(
    workspace_path: str, *, max_files: int = 200,
) -> dict[str, list[str]]:
    """Response-schema class names → their effective field names.

    Parsed with :mod:`ast` rather than regex: a class body needs correct
    bounds (a regex slice running to the next match swallows trailing module
    code and invents fields out of ``try:`` statements) and pydantic response
    models routinely inherit (``class UpcomingBirthdayResponse(BirthdayResponse)``
    declares one field and inherits four). Bases declared in the same workspace
    are resolved so the reported shape is what the endpoint actually emits.

    Best-effort, in the spirit of :func:`discover_routes`: a hint for the
    generator, never a contract. Unparseable files are skipped.

    Exists so acceptance scenarios assert the keys the API ACTUALLY returns.
    Without it the generator sees only ``METHOD /path`` and invents body keys
    from the criterion prose, while the unit-test generator reads the real
    schema source — and two independently-invented shapes cannot both be
    satisfied (lumina 969f8e1c, ``items`` vs ``birthdays``).

    A model a ROUTE declares (``response_model=BirthdayPage``) is included
    whatever it is called: the name heuristic is a fallback for apps that
    declare nothing, not the test of what an endpoint returns. The filter
    alone dropped the envelope on lumina-run11-20260923-0040 —
    ``GET /api/birthdays`` declares ``response_model=BirthdayPage``, which
    matches no suffix in the pattern — so the generator was handed only the
    ITEM shape (``BirthdayResponse``), wrote ``body[0]['first_name']``
    against a ``{"birthdays": [...], "total": ...}`` envelope, and all 10
    acceptance criteria failed and were blamed on production code.
    """
    import ast

    declared: dict[str, list[str]] = {}
    bases: dict[str, list[str]] = {}
    route_declared: set[str] = set()
    scanned = 0
    _skip = {"node_modules", ".venv", ".git", "__pycache__", "tests", "test"}
    for root, dirs, files in os.walk(workspace_path):
        dirs[:] = [d for d in dirs if d not in _skip and not d.startswith(".")]
        for name in files:
            if not name.endswith(".py"):
                continue
            if scanned >= max_files:
                break
            scanned += 1
            path = os.path.join(root, name)
            try:
                with open(path, "r", encoding="utf-8", errors="replace") as fh:
                    text = fh.read()
            except OSError:
                continue
            # Router modules declare response models without ever naming
            # BaseModel, so they must be parsed too — that declaration is
            # the authoritative statement of what the endpoint returns.
            if "BaseModel" not in text and "response_model" not in text:
                continue
            try:
                tree = ast.parse(text)
            except SyntaxError:
                continue
            route_declared |= _route_declared_models(tree)
            for node in ast.walk(tree):
                if not isinstance(node, ast.ClassDef):
                    continue
                fields = [
                    stmt.target.id
                    for stmt in node.body
                    if isinstance(stmt, ast.AnnAssign)
                    and isinstance(stmt.target, ast.Name)
                    and not stmt.target.id.startswith("_")
                    and stmt.target.id != "model_config"
                ]
                declared[node.name] = fields
                bases[node.name] = [
                    b.id for b in node.bases if isinstance(b, ast.Name)
                ]

    def _effective(cls: str, seen: frozenset[str] = frozenset()) -> list[str]:
        """Own fields plus inherited ones, base-first, deduped."""
        if cls in seen:               # defensive: cyclic bases
            return []
        out: list[str] = []
        for base in bases.get(cls, []):
            if base in declared:
                out.extend(_effective(base, seen | {cls}))
        out.extend(declared.get(cls, []))
        return list(dict.fromkeys(out))

    return {
        cls: eff
        for cls in declared
        if (cls in route_declared or _RESPONSE_NAME_RE.search(cls))
        and (eff := _effective(cls))
    }


def _route_declared_models(tree: Any) -> set[str]:
    """Class names any route decorator names via ``response_model=``.

    Handles the plain name (``response_model=BirthdayPage``), a dotted
    reference (``schemas.BirthdayPage``) and a container
    (``response_model=list[BirthdayResponse]``). ``response_model=dict``
    contributes nothing, which is correct — it declares no shape.
    """
    import ast

    found: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for dec in node.decorator_list:
            if not isinstance(dec, ast.Call):
                continue
            for kw in dec.keywords:
                if kw.arg != "response_model":
                    continue
                for sub in ast.walk(kw.value):
                    if isinstance(sub, ast.Name):
                        found.add(sub.id)
                    elif isinstance(sub, ast.Attribute):
                        found.add(sub.attr)
    return found


def _literal_argument(call: Any, name: str, position: Optional[int] = None) -> Optional[str]:
    """A call's string argument by name or position; None when it is not a
    plain string."""
    import ast

    node = next((k.value for k in call.keywords if k.arg == name), None)
    if node is None and position is not None and len(call.args) > position:
        node = call.args[position]
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _router_prefixes(tree: Any) -> dict[str, str]:
    """The ``APIRouter`` variables of a module → the prefix each is given."""
    import ast

    out: dict[str, str] = {}
    for node in ast.walk(tree):
        if not (isinstance(node, (ast.Assign, ast.AnnAssign))
                and isinstance(node.value, ast.Call)):
            continue
        made = node.value.func
        if (getattr(made, "id", "") or getattr(made, "attr", "")) != "APIRouter":
            continue
        for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
            if isinstance(target, ast.Name):
                out[target.id] = _literal_argument(node.value, "prefix") or ""
    return out


def discover_routes(workspace_path: str, *, max_files: int = 200) -> list[dict[str, str]]:
    """Best-effort HTTP route discovery from the application's FastAPI code.

    A route carries the prefix of the ``APIRouter`` it is declared on and the
    one ``include_router`` mounts that router under, where those are plain
    strings. A prefix that is computed is left out, so a path may lack its
    beginning: a hint, not a contract.
    """
    import ast

    declared: list[tuple[str, str, str, str]] = []  # file stem, router, METHOD, path
    mounts: dict[tuple[str, str], str] = {}         # file stem, router → prefix
    skipped = {"node_modules", ".venv", ".git", "__pycache__"}
    scanned = 0
    for root, dirs, files in os.walk(workspace_path):
        dirs[:] = sorted(d for d in dirs if d not in skipped)
        for name in sorted(files):
            if not name.endswith(".py") or scanned >= max_files:
                continue
            scanned += 1
            try:
                with open(os.path.join(root, name), "r", encoding="utf-8",
                          errors="replace") as fh:
                    tree = ast.parse(fh.read())
            except (OSError, SyntaxError, ValueError):
                continue
            stem = os.path.basename(root) if name == "__init__.py" else name[:-3]
            prefixes = _router_prefixes(tree)
            origin: dict[str, tuple[str, str]] = {}  # local name → where it is from
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    for alias in node.names:
                        origin[alias.asname or alias.name] = (
                            (node.module or "").rsplit(".", 1)[-1], alias.name)
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for deco in node.decorator_list:
                        func = getattr(deco, "func", None)
                        if not (isinstance(deco, ast.Call) and isinstance(func, ast.Attribute)
                                and isinstance(func.value, ast.Name)
                                and func.attr in _HTTP_METHODS):
                            continue
                        path = _literal_argument(deco, "path", 0)
                        if path is not None and (not path or path.startswith("/")):
                            on = func.value.id
                            declared.append((stem, on, func.attr.upper(),
                                             prefixes.get(on, "") + path))
                elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                      and node.func.attr == "include_router" and node.args):
                    prefix = _literal_argument(node, "prefix", 1)
                    router = node.args[0]
                    if not prefix:
                        continue
                    if isinstance(router, ast.Attribute) and isinstance(router.value, ast.Name):
                        module = origin.get(router.value.id, ("", router.value.id))[1]
                        mounts[(module, router.attr)] = prefix
                    elif isinstance(router, ast.Name):
                        mounts[origin.get(router.id, (stem, router.id))] = prefix
    routes: list[dict[str, str]] = []
    for stem, on, method, path in declared:
        route = {"method": method, "path": (mounts.get((stem, on), "") + path) or "/"}
        if route not in routes:
            routes.append(route)
    return routes


_CREATE_TABLE_RE = re.compile(
    r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?[\"'`\[]?(\w+)[\"'`\]]?\s*\((.*?)\)\s*;",
    re.IGNORECASE | re.DOTALL,
)


def _split_top_level(body: str) -> list[str]:
    """Split a column list on commas outside parentheses."""
    out, depth, cur = [], 0, []
    for ch in body:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    out.append("".join(cur))
    return [" ".join(p.split()) for p in out if p.strip()]


def discover_db_tables(
    workspace_path: str, *, max_files: int = 300,
) -> dict[str, list[str]]:
    """Real table name → its column definitions, read off the code.

    For ``client.seed(table, rows)``: a scenario that seeds a criterion's
    Given needs the table the APP created, not the one the specification
    describes. The spec's data model says "Employee table"; lumina's schema
    says ``CREATE TABLE IF NOT EXISTS employees``. Seeding from the prose
    alone guesses the name and the NOT NULL columns it must fill.

    Two sources, both best-effort hints like :func:`discover_routes`:
    ``CREATE TABLE`` statements in ``.py``/``.sql`` files (raw SQL, migrations),
    and SQLAlchemy declarative classes (``__tablename__`` plus ``Column`` /
    ``mapped_column`` attributes). Each column is reported with the
    constraints that decide whether a seeded row inserts: type, NOT NULL,
    PRIMARY KEY, DEFAULT, and the table's UNIQUE / FOREIGN KEY clauses.
    """
    import ast

    tables: dict[str, list[str]] = {}
    scanned = 0
    _skip = {"node_modules", ".venv", ".git", "__pycache__", "tests", "test"}
    for root, dirs, files in os.walk(workspace_path):
        dirs[:] = [d for d in dirs if d not in _skip and not d.startswith(".")]
        for name in files:
            if not name.endswith((".py", ".sql")) or scanned >= max_files:
                continue
            scanned += 1
            try:
                with open(os.path.join(root, name), "r", encoding="utf-8",
                          errors="replace") as fh:
                    text = fh.read()
            except OSError:
                continue
            for table, body in _CREATE_TABLE_RE.findall(text):
                # Table constraints stay: UNIQUE and FOREIGN KEY decide whether
                # a seeded row inserts as surely as NOT NULL does.
                cols = _split_top_level(body)
                if cols:
                    tables.setdefault(table, cols)
            if not name.endswith(".py") or "__tablename__" not in text:
                continue
            try:
                tree = ast.parse(text)
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef):
                    found = _sqlalchemy_table(node)
                    if found:
                        tables.setdefault(found[0], found[1])
    return tables


def _sqlalchemy_table(node: Any) -> "Optional[tuple[str, list[str]]]":
    """``(tablename, column descriptions)`` for a declarative model class."""
    import ast

    tablename = ""
    cols: list[str] = []
    for stmt in node.body:
        target = value = None
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            target, value = stmt.targets[0], stmt.value
        elif isinstance(stmt, ast.AnnAssign):
            target, value = stmt.target, stmt.value
        if not isinstance(target, ast.Name):
            continue
        if target.id == "__tablename__" and isinstance(value, ast.Constant):
            tablename = str(value.value)
            continue
        if not (isinstance(value, ast.Call)
                and getattr(value.func, "id", getattr(value.func, "attr", ""))
                in ("Column", "mapped_column")):
            continue
        desc = [target.id]
        for arg in value.args:
            kind = getattr(arg, "id", None) or getattr(getattr(arg, "func", None), "id", None)
            if kind:
                desc.append(kind.upper())
                break
        kw = {k.arg: k.value for k in value.keywords if k.arg}
        if isinstance(kw.get("primary_key"), ast.Constant) and kw["primary_key"].value:
            desc.append("PRIMARY KEY")
        if isinstance(kw.get("nullable"), ast.Constant) and kw["nullable"].value is False:
            desc.append("NOT NULL")
        # ``server_default`` lands in the DDL, so a raw INSERT gets it.
        # ``default`` is applied by the ORM in Python and never reaches the
        # database, so a seeded row that omits the column inserts NULL (or
        # fails, when the column is NOT NULL). Reporting both as "DEFAULT"
        # told the generator it could leave ``category`` out of a seed and
        # the insert then failed on a NOT NULL violation — lumina 01a164b2.
        if "server_default" in kw:
            desc.append("DEFAULT")
        elif "default" in kw:
            desc.append("PYTHON-DEFAULT")
        cols.append(" ".join(desc))
    return (tablename, cols) if tablename and cols else None


def discover_route_response_literals(
    workspace_path: str, *, max_files: int = 200,
) -> dict[str, list[str]]:
    """Endpoint → the keys of the dict literal its handler actually returns.

    The companion to :func:`discover_response_models`, for the endpoints that
    one cannot see. A route declaring ``response_model=dict`` (or nothing)
    declares no shape, so there is no class to read — but the handler
    frequently spells the envelope out:

        @router.get("/upcoming", response_model=dict)
        def get_upcoming(...) -> dict:
            return {"birthdays": [u.model_dump() for u in upcoming]}

    lumina-run15-20260924-1423: with no shape for that endpoint the scenario
    generator guessed a bare list and wrote
    ``[item['first_name'] for item in data]``, which iterates a dict's KEYS.
    Eight of ten acceptance criteria failed on it, while the sibling endpoint
    — which declares ``response_model=BirthdayPage`` — passed, because
    ``ba2f949`` had given the generator its real keys.

    Only routes with no usable declared model are inspected: a declared model
    is the authority, and a handler that returns a model instance has no dict
    literal to read anyway. Keys are the literal's top-level string keys, in
    source order. Best-effort, like every discovery helper here.
    """
    import ast

    out: dict[str, list[str]] = {}
    scanned = 0
    _skip = {"node_modules", ".venv", ".git", "__pycache__", "tests", "test"}
    for root, dirs, files in os.walk(workspace_path):
        dirs[:] = [d for d in dirs if d not in _skip and not d.startswith(".")]
        for name in files:
            if not name.endswith(".py") or scanned >= max_files:
                continue
            scanned += 1
            path = os.path.join(root, name)
            try:
                with open(path, "r", encoding="utf-8", errors="replace") as fh:
                    text = fh.read()
            except OSError:
                continue
            if "response_model" not in text and "@router" not in text \
                    and "@app" not in text:
                continue
            try:
                tree = ast.parse(text)
            except SyntaxError:
                continue
            prefixes = _router_prefixes(tree)
            for node in ast.walk(tree):
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                route = _route_of(node, prefixes)
                if route is None:
                    continue
                method, full_path, declares_shape = route
                if declares_shape:
                    continue  # the declared model is the authority
                keys = _returned_dict_keys(node)
                if keys:
                    out[f"{method} {full_path} (returned body)"] = keys
    return out


def _route_of(
    node: Any, prefixes: dict[str, str],
) -> "Optional[tuple[str, str, bool]]":
    """``(METHOD, path, declares_a_shape)`` for a route handler, else None."""
    import ast

    for dec in node.decorator_list:
        if not isinstance(dec, ast.Call) or not isinstance(dec.func, ast.Attribute):
            continue
        method = dec.func.attr.upper()
        if method not in ("GET", "POST", "PUT", "PATCH", "DELETE"):
            continue
        sub = ""
        if dec.args and isinstance(dec.args[0], ast.Constant) \
                and isinstance(dec.args[0].value, str):
            sub = dec.args[0].value
        declares = False
        for kw in dec.keywords:
            if kw.arg != "response_model":
                continue
            # ``response_model=dict`` / ``=None`` name no shape; anything
            # else does (a class, a dotted ref, a container of one).
            names = {
                n.id for n in ast.walk(kw.value) if isinstance(n, ast.Name)
            } | {
                a.attr for a in ast.walk(kw.value) if isinstance(a, ast.Attribute)
            }
            declares = bool(names - {"dict", "Dict", "Any", "None", "list",
                                     "List"})
        on = getattr(dec.func.value, "id", "")
        return method, (prefixes.get(on, "") + sub) or "/", declares
    return None


def _returned_dict_keys(node: Any) -> list[str]:
    """Top-level string keys of the dict literals a function returns."""
    import ast

    keys: list[str] = []
    for sub in ast.walk(node):
        if not isinstance(sub, ast.Return) or not isinstance(sub.value, ast.Dict):
            continue
        for k in sub.value.keys:
            if isinstance(k, ast.Constant) and isinstance(k.value, str):
                if k.value not in keys:
                    keys.append(k.value)
    return keys


#: Budget for the cross-cutting rules block. Larger than the per-file
#: excerpt budget because this is the CONTRACT the scenarios must satisfy,
#: not background: for lumina it is ~7.5 KB covering product decisions,
#: assumptions, data model, time/date semantics, API conventions, success
#: and error response shapes, frontend routing, deployment and test
#: conventions. Cutting it to the 6 KB excerpt budget dropped the error
#: shapes, which is exactly the kind of rule a scenario gets wrong.
_CROSS_CUTTING_MAX_CHARS = 12000


def _with_hand_note(text: str, by_hand: list[str]) -> str:
    """The criteria prose, naming the scenarios that are checked by hand."""
    if not text or not by_hand:
        return text
    return (f"{text}\n\nWrite no scenario for these; they are checked by hand:\n"
            + "\n".join(f"- {title}" for title in by_hand))


def _story_criteria_text(
    workspace_path: str, story_key: str, *, max_chars: int = 6000,
) -> str:
    """The story's acceptance-criteria prose, or "".

    ``requirements.body`` holds the verbatim spec block that ingest already
    stored — the Given/When/Then with its concrete dates and values. Only
    the criteria section is returned; the "As a / I want" preamble adds
    nothing a scenario writer can act on. Policy criteria copied into the story
    (ADR-0004) are stated elsewhere in the spec, so their steps follow.
    """
    try:
        from harness import story_state as sst
        app = sst.app_name_for_workspace(workspace_path)
        conn = sst.open_story_db(workspace_path=workspace_path)
        try:
            req = sst.get_requirement_by_key(conn, app, story_key)
            story = sst.get_story(conn, app, story_key)
            rows = (sst.list_acceptance_criteria(conn, app, story["id"])
                    if story else [])
        finally:
            conn.close()
    except Exception as exc:  # noqa: BLE001 — context assembly is best-effort
        logger.debug("[acceptance_gen] criteria text unavailable: %s", exc)
        return ""
    body = str((req or {}).get("body") or "")
    lowered = body.lower()
    marker = lowered.find("acceptance criteria")
    if marker != -1:
        body = body[marker:]
        nl = body.find("\n")
        if nl != -1:
            body = body[nl + 1:]
    parts = [body.strip()[:max_chars]]
    parts.extend(
        f"Scenario: {ac['text']}\n  " + ac["detail"].replace("\n", "\n  ")
        for ac in rows
        if str(ac.get("text") or "").startswith("[NFR:") and ac.get("detail")
        and not ac.get("manual"))
    return "\n\n".join(part for part in parts if part)


def criterion_as_specified(
    workspace_path: str, ac_key: str, *, max_chars: int = 1500,
) -> str:
    """One criterion's title and Given/When/Then, or "".

    For a reader that must judge a single criterion — the reflection judge
    weighing two criteria a proved contradiction sets against each other, or the
    test-edit reviewer — rather than write a whole story.
    """
    from harness import story_state as sst
    try:
        conn = sst.open_story_db(workspace_path=workspace_path)
        try:
            row = sst.get_ac_by_key(
                conn, sst.app_name_for_workspace(workspace_path), ac_key)
        finally:
            conn.close()
    except Exception as exc:  # noqa: BLE001 — best-effort lookup
        logger.debug("[acceptance_gen] criterion unavailable: %s", exc)
        return ""
    if not row:
        return ""
    return spec_criteria.statement(
        row.get("text") or "", row.get("detail") or "")[:max_chars]


def _cross_cutting_rules(
    workspace_path: str, *, max_chars: int = _CROSS_CUTTING_MAX_CHARS,
) -> str:
    """The requirements document's shared rules, or ``""``.

    Reuses ``spec_slice.cross_cutting_context`` (ADR-0008) — everything that is
    not a story body — so the acceptance generator and the repair loop reason
    from the same rules. This took only the text above the first
    EPIC/FEAT/STORY heading, which in a spec that opens with its epic is the
    document title: lumina's writer got 230 characters and none of the rules.
    The traceability matrix is not a rule and is left out. When the text must
    be cut, the assumptions are kept: they are where decisions are recorded.
    """
    path = os.path.join(workspace_path, "docs", "SPEC_REQUIREMENTS.md")
    if not os.path.isfile(path):
        return ""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            text = fh.read()
    except OSError:
        return ""
    try:
        from harness.spec_slice import cross_cutting_context
        head = cross_cutting_context(text)
    except Exception:  # noqa: BLE001 — discovery is best-effort
        return ""
    head = _TRACE_MATRIX_RE.sub("", head)
    # The table of what is checked by hand is the spec check's record, with
    # its fingerprints; a criterion's own mark already says it is checked by
    # hand. Left in, it went into every story's prompt (review of the spec
    # sync, 2026-12-09).
    head = spec_criteria.section_re("Checked by hand").sub("", head)
    if len(head) <= max_chars:
        return head
    decided = _ASSUMPTIONS_RE.search(head)
    if decided and len(decided.group(0)) < max_chars:
        kept = decided.group(0)
        rest = head[:decided.start()] + head[decided.end():]
        return _trim_at_section(rest, max_chars - len(kept)) + "\n" + kept
    return _trim_at_section(head, max_chars)


def _trim_at_section(head: str, max_chars: int) -> str:
    if len(head) <= max_chars:
        return head
    # Trim at a section boundary. A mid-section cut is worse than a shorter
    # block: it silently drops the tail of a rule the generator is being
    # told to obey, and the error-shape conventions sit at the end.
    cut = head.rfind("\n## ", 0, max_chars)
    return head[:cut] if cut > 0 else head[:max_chars]


_TRACE_MATRIX_RE = spec_criteria.section_re("Traceability matrix")
_ASSUMPTIONS_RE = spec_criteria.section_re("Assumptions", exact=False)

#: Budget for the architecture excerpt. Sibling of
#: ``_CROSS_CUTTING_MAX_CHARS`` and sized the same way: large enough to carry
#: the contract and error-shape sections together, since those are what an
#: assertion is written against.
_ARCH_EXCERPT_MAX_CHARS = 12000

#: Section headings that define RESPONSE SHAPE rather than behaviour. These are
#: always selected regardless of the story, because every assertion about a
#: response body depends on them and they are nowhere near the top of the file.
_SHAPE_SECTION_RE = re.compile(
    r"error\s*handling|error\s*envelope|api\s*(convention|contract|design)|"
    r"response\s*(shape|format|envelope)|convention|security\s*boundar|"
    r"edge\s*case|test\s*matrix",
    re.IGNORECASE,
)

_MD_HEADING_RE = re.compile(r"^(#{2,4})\s+(.*)$", re.MULTILINE)


def _split_md_sections(text: str) -> list[tuple[str, str]]:
    """``[(heading, body_including_heading), ...]`` for a Markdown document.

    Content above the first heading is returned under the heading ``""`` so a
    document's preamble is never silently dropped.
    """
    matches = list(_MD_HEADING_RE.finditer(text or ""))
    if not matches:
        return [("", text or "")]
    out: list[tuple[str, str]] = []
    if matches[0].start() > 0:
        out.append(("", text[: matches[0].start()]))
    for idx, m in enumerate(matches):
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        out.append((m.group(2).strip(), text[m.start():end]))
    return out


def architecture_contract_excerpt(
    workspace_path: str,
    *,
    routes: "Iterable[str]" = (),
    max_chars: int = _ARCH_EXCERPT_MAX_CHARS,
) -> str:
    """The architecture sections an assertion actually depends on.

    Replaces a blind ``fh.read(max_chars)`` of ``SPEC_ARCHITECTURE.md``, which
    was a head truncation: on lumina the doc is 48,812 bytes / 772 lines and
    the 6,000-char excerpt ended at **line 96** — the overview and the start of
    the module inventory. It never reached the API contract sections, "Error
    handling" (line 496), or the "Edge Case & Security Test Matrix" (line 564).

    So the component whose whole job is writing assertions against API
    contracts could not see the contracts, and the one document that defines
    the error envelope was structurally invisible to it. Meanwhile the
    requirements doc states the same contract in shorthand --
    ``404 { code: "NOT_FOUND" }`` -- and IS fully visible, so the generator
    wrote ``body['code']`` against a nested ``{"error": {...}}`` envelope. That
    test cannot pass without breaking the envelope everywhere, repair may not
    edit tests, and regeneration anchors on the same criterion, so it rewrote
    the same wrong assertion until the class cap killed run 11 at 4/16.

    Selection, in document order so the result reads like the document:
      * every section whose heading names a response-shape or security
        convention (:data:`_SHAPE_SECTION_RE`) -- always, story-independent;
      * every section mentioning one of this story's ``routes``;
      * the preamble/overview, with whatever budget remains.

    Sections are kept whole: a mid-section cut drops the tail of the rule it
    was quoting, which is how this failed in the first place.
    """
    path = os.path.join(workspace_path, "docs", "SPEC_ARCHITECTURE.md")
    if not os.path.isfile(path):
        return ""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            text = fh.read()
    except OSError:
        return ""
    # The API contract block is given whole, on its own.
    sections = _split_md_sections(api_contract.without_block(text))
    _routes = [str(r).strip() for r in (routes or ()) if str(r).strip()]

    shape: list[int] = []
    routey: list[int] = []
    preamble: list[int] = []
    for idx, (heading, body) in enumerate(sections):
        if heading and _SHAPE_SECTION_RE.search(heading):
            shape.append(idx)
        elif _routes and any(r in body for r in _routes):
            routey.append(idx)
        elif not heading:
            preamble.append(idx)

    chosen: dict[int, str] = {}
    used = 0
    # Shape first: it is the smallest, most load-bearing content and must not
    # lose its budget to a long route section.
    for group in (shape, routey, preamble):
        for idx in group:
            body = sections[idx][1]
            if used + len(body) > max_chars:
                if chosen:
                    continue
                # Nothing has landed yet and this one alone overflows. An
                # empty excerpt is worse than a clipped one, but returning it
                # whole is worse still: a heading-less document is ONE
                # section, so "always include at least one" would have handed
                # the prompt the entire file (50,000 chars against a 100-char
                # budget, in the test that caught this).
                body = body[:max_chars]
            chosen[idx] = body
            used += len(body)
    if not chosen:
        return api_contract.without_block(text)[:max_chars]
    return "\n".join(
        chosen[idx].rstrip() for idx in sorted(chosen)
    ).strip()


def _read_excerpt(workspace_path: str, rel: str, *, max_chars: int) -> str:
    path = os.path.join(workspace_path, rel)
    if not os.path.isfile(path):
        return ""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return fh.read(max_chars)
    except OSError:
        return ""


_APP_FACTORY_RE = re.compile(r"^\s*def\s+create_app\s*\(", re.MULTILINE)
_APP_SINGLETON_RE = re.compile(r"^\s*app\s*(?::\s*FastAPI\s*)?=\s*FastAPI\s*\(", re.MULTILINE)


def discover_app_factory(workspace_path: str, *, max_files: int = 300) -> Optional[dict[str, str]]:
    """Best-effort discovery of the FastAPI app entrypoint for the conftest.

    Returns ``{"module": "server.app.main", "symbol": "create_app", "kind":
    "factory"|"singleton"}`` or None. The dotted module path is derived from the
    file's path relative to the workspace root. None → the node cannot build a
    ``client`` fixture and every integration AC safely defers (dependency-blocked).
    """
    factory: Optional[dict[str, str]] = None
    singleton: Optional[dict[str, str]] = None
    _skip = {"node_modules", ".venv", ".git", "__pycache__", "tests", "test"}
    scanned = 0
    for root, _dirs, files in os.walk(workspace_path):
        rel = os.path.relpath(root, workspace_path)
        if rel != "." and _skip.intersection(rel.split(os.sep)):
            continue
        for name in files:
            if not name.endswith(".py"):
                continue
            if scanned >= max_files:
                break
            scanned += 1
            path = os.path.join(root, name)
            try:
                with open(path, "r", encoding="utf-8", errors="replace") as fh:
                    text = fh.read()
            except OSError:
                continue
            module = os.path.relpath(path, workspace_path).replace(os.sep, ".")[:-3]
            if factory is None and _APP_FACTORY_RE.search(text):
                factory = {"module": module, "symbol": "create_app", "kind": "factory"}
            if singleton is None and _APP_SINGLETON_RE.search(text):
                singleton = {"module": module, "symbol": "app", "kind": "singleton"}
    return factory or singleton


# pydantic-settings config classes expose every field as an env var. A DB-path
# field is therefore controllable via ``{PREFIX}{FIELD_UPPER}`` — where PREFIX is
# the class's declared ``env_prefix`` or, far more commonly, nothing at all.
# Discovering that var is what lets the conftest give each test its own database.
#
# ``env_prefix`` is OPTIONAL: pydantic-settings defaults to the empty prefix, so
# a plain ``class Settings(BaseSettings): database_url: str = ...`` is driven by
# ``DATABASE_URL``. Requiring an explicit prefix (as this did) silently disabled
# isolation for the majority of real apps — lumina session 01a079dc burned nine
# repair rounds and a HITL on one shared ``./birthday_manager.db`` because of it.
_ENV_PREFIX_RE = re.compile(r"env_prefix\s*=\s*[\"']([A-Za-z0-9_]*)[\"']")
# ``BaseSettings`` anchors the match to a real settings class, which is what
# makes the empty-prefix default safe to assume.
_BASE_SETTINGS_RE = re.compile(r"\bBaseSettings\b")
# Path-valued DB fields (a bare filesystem path) and URL-valued ones (a
# SQLAlchemy/DSN URL). The two need DIFFERENT override values, so they are
# matched separately rather than lumped into one alternation.
_DB_PATH_FIELD_RE = re.compile(
    r"^\s*(db_path|database_path|db_file|db_filename|sqlite_path|sqlite_file)\s*[:=]",
    re.MULTILINE,
)
_DB_URL_FIELD_RE = re.compile(
    r"^\s*(database_url|database_uri|db_url|db_uri|db_dsn|database_dsn"
    r"|sqlalchemy_database_uri|sqlalchemy_database_url)\s*[:=]",
    re.MULTILINE,
)

#: ``kind`` values for :class:`DbOverride` — how the env var's value is shaped.
DB_VALUE_PATH = "path"
DB_VALUE_URL = "url"


@dataclass(frozen=True)
class DbOverride:
    """The env var that re-points an app's database, and its value shape.

    ``kind`` is :data:`DB_VALUE_PATH` when the app wants a bare filesystem path
    (``LUMINA_DB_PATH=/tmp/x/acceptance.db``) or :data:`DB_VALUE_URL` when it
    wants a SQLAlchemy-style URL (``DATABASE_URL=sqlite:////tmp/x/acceptance.db``).
    Writing a bare path into a URL-shaped setting produces an app that cannot
    build its engine, so the distinction is load-bearing.
    """

    env_var: str
    kind: str = DB_VALUE_PATH


def _override_kind_for_name(env_var: str) -> str:
    """Infer the value shape from an env var NAME alone.

    Used for the operator-supplied ``acceptance.db_path_env`` override, where
    there is no source field to inspect.
    """
    tail = env_var.rsplit("_", 1)[-1].upper()
    return DB_VALUE_URL if tail in ("URL", "URI", "DSN") else DB_VALUE_PATH


def discover_db_override(
    workspace_path: str, *, max_files: int = 300,
) -> Optional[DbOverride]:
    """Best-effort discovery of the env var that overrides the app's database.

    Looks for a pydantic-settings class (``BaseSettings``) carrying a DB-path or
    DB-URL field, and returns ``{PREFIX}{FIELD_UPPER}`` with the value shape the
    field expects. ``env_prefix`` is honoured when declared and treated as empty
    when it isn't — matching pydantic-settings' own default.

    Returns None when nothing matches; the caller then renders a conftest with
    no isolation AND must tell the scenario generator that the DB is shared.
    """
    _skip = {"node_modules", ".venv", ".git", "__pycache__", "tests", "test"}
    scanned = 0
    for root, _dirs, files in os.walk(workspace_path):
        rel = os.path.relpath(root, workspace_path)
        if rel != "." and _skip.intersection(rel.split(os.sep)):
            continue
        for name in files:
            if not name.endswith(".py"):
                continue
            if scanned >= max_files:
                return None
            scanned += 1
            try:
                with open(os.path.join(root, name), "r", encoding="utf-8", errors="replace") as fh:
                    text = fh.read()
            except OSError:
                continue
            if not _BASE_SETTINGS_RE.search(text):
                continue
            pm = _ENV_PREFIX_RE.search(text)
            prefix = pm.group(1) if pm else ""
            # Prefer an explicit path field: it needs no value rewriting.
            fm = _DB_PATH_FIELD_RE.search(text)
            if fm:
                return DbOverride(f"{prefix}{fm.group(1).upper()}", DB_VALUE_PATH)
            fm = _DB_URL_FIELD_RE.search(text)
            if fm:
                return DbOverride(f"{prefix}{fm.group(1).upper()}", DB_VALUE_URL)
    return None


def discover_db_env_var(workspace_path: str, *, max_files: int = 300) -> Optional[str]:
    """Name-only view of :func:`discover_db_override` (back-compat shim)."""
    found = discover_db_override(workspace_path, max_files=max_files)
    return found.env_var if found else None


#: The one credential every generated suite authenticates with. Long enough
#: to satisfy a minimum-length check on a bearer token, and obviously not a
#: real secret. It lives in the conftest, never in a test.
ACCEPTANCE_CREDENTIAL = "acceptance-test-credential-0123456789abcdef"

#: A settings field (or env var) that holds the credential a client must send.
#: Matches on the NAME ENDING (``token``, ``api_token``, ``api_key``) so
#: ``rate_limit_per_minute`` and ``token_ttl`` are not mistaken for one, and
#: excludes the secrets an app keeps for ITSELF — a JWT signing key is not a
#: credential a client presents.
_CREDENTIAL_NAME_RE = re.compile(r"(?:^|_)(?:token|api_?key)$", re.IGNORECASE)
_CREDENTIAL_EXCLUDE_RE = re.compile(
    r"secret|csrf|jwt|refresh|signing|salt|encrypt|public|webhook",
    re.IGNORECASE,
)
_ENV_READ_RE = re.compile(
    r"""os\.(?:environ(?:\.get)?\s*[\[(]|getenv\s*\()\s*["']([A-Za-z0-9_]+)["']"""
)
_API_KEY_HEADER_RE = re.compile(
    r"""APIKeyHeader\s*\(\s*(?:name\s*=\s*)?["']([^"']+)["']"""
)
#: A bearer scheme object: ``HTTPBearer(...)``, ``OAuth2PasswordBearer(...)``.
#: A call, so a docstring that says "bearer token" is not one.
_BEARER_CALL_RE = re.compile(r"\b\w*Bearer\s*\(")
#: ``Header(..., alias="X-Api-Key")``.
_HEADER_ALIAS_RE = re.compile(
    r"""\bHeader\s*\([^()]*?\balias\s*=\s*["']([A-Za-z0-9_-]+)["']"""
)
#: ``request.headers.get("X-Api-Key")`` / ``request.headers["X-Api-Key"]``.
_HEADERS_READ_RE = re.compile(
    r"""\bheaders\s*(?:\.get\s*\(|\[)\s*["']([A-Za-z0-9_-]+)["']"""
)


@dataclass(frozen=True)
class AuthContract:
    """How the app wants to be authenticated, and the env var that sets it.

    ``header``/``scheme`` say how a client presents the credential
    (``Authorization: Bearer <credential>``, or ``X-API-Key: <credential>``
    with an empty scheme); ``env_var`` is the setting the app reads it from,
    which is how the conftest decides what the valid credential IS.
    """

    env_var: str
    header: str = "Authorization"
    scheme: str = "Bearer "

    def header_value(self) -> str:
        return f"{self.scheme}{ACCEPTANCE_CREDENTIAL}"


def _is_credential_name(name: str) -> bool:
    return bool(
        _CREDENTIAL_NAME_RE.search(name)
        and not _CREDENTIAL_EXCLUDE_RE.search(name)
    )


def _header_core(header: str) -> str:
    """``X-Api-Key`` → ``api_key``: the header as a settings-style name."""
    name = header.strip().lower().replace("-", "_")
    return name[2:] if name.startswith("x_") else name


def _is_credential_header(header: str) -> bool:
    core = _header_core(header)
    return core == "authorization" or _is_credential_name(core)


@dataclass(frozen=True)
class AuthScheme:
    """Where the app reads the credential a client presents, and how."""

    header: str
    scheme: str
    file: str   # workspace-relative
    line: int


def _header_params(text: str) -> list[tuple[str, int]]:
    """``(header, line)`` for each endpoint or dependency parameter that
    FastAPI fills from a request header: ``x_api_key: str = Header(...)`` or
    ``Annotated[str, Header(alias="X-Api-Key")]``. A parameter without an
    alias reads the header its name gives, underscores as hyphens."""
    import ast

    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []

    def header_call(node: Optional[ast.AST]) -> Optional[ast.Call]:
        for sub in ast.walk(node) if node is not None else ():
            if isinstance(sub, ast.Call):
                func = sub.func
                name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
                if name == "Header":
                    return sub
        return None

    out: list[tuple[str, int]] = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        args = node.args
        positional = [*args.posonlyargs, *args.args]
        defaults: dict[str, ast.AST] = dict(zip(
            [a.arg for a in positional[len(positional) - len(args.defaults):]],
            args.defaults))
        defaults.update({a.arg: d for a, d in zip(args.kwonlyargs, args.kw_defaults) if d})
        for arg in [*positional, *args.kwonlyargs]:
            call = header_call(defaults.get(arg.arg)) or header_call(arg.annotation)
            if call is None:
                continue
            alias = next((k.value.value for k in call.keywords
                          if k.arg == "alias" and isinstance(k.value, ast.Constant)
                          and isinstance(k.value.value, str)), None)
            out.append((alias or arg.arg.replace("_", "-"), arg.lineno))
    return out


def auth_schemes_in(text: str, rel: str = "") -> list[AuthScheme]:
    """Every place in one Python source file that reads a client credential.

    The scheme objects (``HTTPBearer``, ``APIKeyHeader``) are only one way to
    do it. An app may take the header as a parameter (``Header(alias=...)``)
    or read ``request.headers`` in a dependency or middleware; seeing only the
    scheme objects left the suite without a credential while the app demanded
    one (lumina 01a25661's architecture puts ``X-Api-Key`` on every route).
    """
    found: list[AuthScheme] = []
    seen: set[str] = set()

    def line_of(offset: int) -> int:
        return text.count("\n", 0, offset) + 1

    def add(header: str, line: int) -> None:
        if not _is_credential_header(header) or header.lower() in seen:
            return
        seen.add(header.lower())
        # The Authorization header carries a scheme; by convention, Bearer.
        scheme = "Bearer " if _header_core(header) == "authorization" else ""
        found.append(AuthScheme(
            "Authorization" if scheme else header, scheme, rel, line))

    marks: list[tuple[int, str]] = []
    marks += [(line_of(m.start()), "Authorization") for m in _BEARER_CALL_RE.finditer(text)]
    marks += [(line_of(m.start()), m.group(1)) for m in _API_KEY_HEADER_RE.finditer(text)]
    marks += [(line_of(m.start()), m.group(1)) for m in _HEADER_ALIAS_RE.finditer(text)]
    marks += [(line_of(m.start()), m.group(1)) for m in _HEADERS_READ_RE.finditer(text)]
    marks += [(line, header) for header, line in _header_params(text)]
    for line, header in sorted(marks):
        add(header, line)
    return found


def _production_py_files(workspace_path: str, max_files: int) -> list[tuple[str, str]]:
    """``(path, workspace-relative path)`` of the app's Python files, in a
    stable order, skipping tests and dependencies."""
    skip = {"node_modules", ".venv", ".git", "__pycache__", "tests", "test"}
    out: list[tuple[str, str]] = []
    for root, dirs, files in os.walk(workspace_path):
        dirs[:] = sorted(d for d in dirs if d not in skip and not d.startswith("."))
        for name in sorted(files):
            if not name.endswith(".py") or name.startswith("test_") or name == "conftest.py":
                continue
            if len(out) >= max_files:
                return out
            path = os.path.join(root, name)
            out.append((path, os.path.relpath(path, workspace_path)))
    return out


def find_auth_schemes(workspace_path: str, *, max_files: int = 300) -> list[AuthScheme]:
    """Every place the app reads a client credential, bearer schemes first."""
    found: list[AuthScheme] = []
    for path, rel in _production_py_files(workspace_path, max_files):
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                found += auth_schemes_in(fh.read(), rel)
        except OSError:
            continue
    return sorted(found, key=lambda s: s.scheme == "")


def _credential_var_for(env_vars: list[str], header: str) -> str:
    """The env var that holds what ``header`` carries: ``X-Api-Key`` takes
    ``…_API_KEY`` before any other credential the app reads."""
    core = _header_core(header)
    core = "token" if core == "authorization" else core
    suffix = core.upper().replace("APIKEY", "API_KEY")
    return next((v for v in env_vars if v.upper().endswith(suffix)), env_vars[0])


def _settings_credential_vars(text: str) -> list[str]:
    """Env vars of credential-named fields on ``BaseSettings`` subclasses."""
    import ast

    if not _BASE_SETTINGS_RE.search(text):
        return []
    pm = _ENV_PREFIX_RE.search(text)
    prefix = pm.group(1) if pm else ""
    names: list[str] = []
    try:
        tree = ast.parse(text)
    except SyntaxError:
        # A file the model is mid-edit on still declares its fields; fall back
        # to class-attribute indentation rather than losing the contract.
        for m in re.finditer(r"^ {4}([A-Za-z_]\w*)\s*[:=]", text, re.MULTILINE):
            names.append(m.group(1))
    else:
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            if not any("BaseSettings" in ast.dump(b) for b in node.bases):
                continue
            for item in node.body:
                if isinstance(item, ast.AnnAssign) and isinstance(
                    item.target, ast.Name
                ):
                    names.append(item.target.id)
                elif isinstance(item, ast.Assign):
                    names.extend(
                        t.id for t in item.targets if isinstance(t, ast.Name)
                    )
    return [f"{prefix}{n.upper()}" for n in names if _is_credential_name(n)]


def discover_auth_contract(
    workspace_path: str, *, max_files: int = 300,
) -> Optional[AuthContract]:
    """The credential the app requires and how a client presents it.

    Needs BOTH halves and returns None without either: an env var the app
    reads its credential from (a ``BaseSettings`` field named like a token, or
    a literal ``os.environ`` read of one), and a place the app reads the
    credential from a request (:func:`find_auth_schemes`: a bearer scheme, an
    ``APIKeyHeader``, a ``Header`` parameter or a ``request.headers`` read).
    The env var chosen is the one named like the header (``X-Api-Key`` takes
    ``…_API_KEY``). Half a contract would tell the generator to rely on an
    authentication the fixture cannot give; ``contract_probe`` reports that
    case instead.

    Exists because the generated suite had NO authentication contract at all.
    The app required a bearer token on every endpoint (the spec's NFR), the
    conftest provisioned none, and each scenario invented its own: an
    environment lookup with a ``test-token`` fallback, a hard-coded
    ``Bearer test-token``, or nothing. lumina run 01a226da then failed 23
    tests with ``UNAUTHORIZED`` and repair bent production — a hard-coded
    fallback token in ``security.py`` — toward a credential that matched none
    of them. Who owns the credential is a property of the test environment,
    so the test environment owns it.
    """
    env_vars: list[str] = []
    for path, _rel in _production_py_files(workspace_path, max_files):
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                text = fh.read()
        except OSError:
            continue
        for v in _settings_credential_vars(text):
            if v not in env_vars:
                env_vars.append(v)
        for m in _ENV_READ_RE.finditer(text):
            v = m.group(1)
            if _is_credential_name(v) and v not in env_vars:
                env_vars.append(v)
    if not env_vars:
        return None
    schemes = find_auth_schemes(workspace_path, max_files=max_files)
    if not schemes:
        return None
    scheme = schemes[0]
    return AuthContract(
        _credential_var_for(env_vars, scheme.header), scheme.header, scheme.scheme)


def auth_contract_from_conftest(conftest_text: str) -> Optional[AuthContract]:
    """The contract a rendered conftest provides, read back from its constants.

    The regeneration path has no discovery of its own and must agree with the
    suite it is rewriting; the conftest on disk is that suite's source of
    truth (``db_isolated`` and ``clock_available`` are read the same way).
    """
    import ast

    def _const(name: str) -> Optional[str]:
        m = re.search(rf"^{name} = (.+)$", conftest_text, re.MULTILINE)
        if not m:
            return None
        try:
            value = ast.literal_eval(m.group(1).strip())
        except (ValueError, SyntaxError):
            return None
        return value if isinstance(value, str) else None

    env = _const("_ACCEPTANCE_AUTH_ENV")
    header = _const("_ACCEPTANCE_AUTH_HEADER")
    scheme = _const("_ACCEPTANCE_AUTH_SCHEME")
    if not env or not header or scheme is None:
        return None
    return AuthContract(env, header, scheme)


# Self-contained (stdlib-only) seed applier inlined into the generated conftest.
# It CANNOT import teane's harness package — the conftest runs in the workspace
# sandbox, which has none of teane installed. Inserts into the already-migrated
# schema; unknown columns / bad rows are skipped per-row so a schema drift can
# never break the fixture (the run engine would defer, never false-fail).
_SEED_APPLIER_SRC = '''\
def _apply_seed(db_path):
    import json, os, sqlite3
    _p = os.path.join(os.path.dirname(__file__), "seed.json")
    if not os.path.isfile(_p):
        return
    try:
        with open(_p, encoding="utf-8") as _fh:
            _tables = (json.load(_fh) or {}).get("tables", {})
    except Exception:
        return
    _conn = sqlite3.connect(db_path)
    try:
        for _t, _rows in _tables.items():
            for _row in (_rows or []):
                _cols = [k for k in _row if not k.startswith("_")]
                if not _cols:
                    continue
                _vals = [
                    json.dumps(_row[c]) if isinstance(_row[c], (dict, list)) else _row[c]
                    for c in _cols
                ]
                _ph = ",".join("?" for _ in _cols)
                try:
                    _conn.execute(
                        "INSERT INTO %s (%s) VALUES (%s)" % (_t, ",".join(_cols), _ph),
                        _vals,
                    )
                except Exception:
                    continue
        _conn.commit()
    finally:
        _conn.close()
'''


#: ``client.anonymous()`` — the same app, no credential. Defined on the client
#: so a test never constructs one (and never learns how the app is built).
_ANONYMOUS_METHOD_SRC = '''
    def anonymous(self):
        """A client for the SAME app and database that carries NO credential.

        For a criterion about a missing credential. The fixture's own client
        sends the valid one on every request, so "no credential" has to be a
        different client.
        """
        _c = _Client(self.app, base_url=_ACCEPTANCE_BASE_URL,
                     raise_server_exceptions=False)
        _c._acceptance_db = getattr(self, "_acceptance_db", None)
        return _c
'''


# ``client.seed(table, rows)`` — a criterion's Given, inserted straight into the
# test's own database (see _ARRANGE_SEED_RULE for why not through the API).
# Rendered into EVERY conftest, isolated or not: the conftest is re-rendered on
# each acceptance pass while test files persist, and a method that comes and
# goes with discovery is the freeze_today withdrawal of lumina-run18 again.
# Without isolation there is no per-test database to write to, so the call
# fails saying exactly that. A failed insert names the tables and columns the
# database really has, so whoever reads the failure sees the test's mistake.
#
# The method binds itself to the REAL schema at run time (``PRAGMA
# table_info``) rather than trusting the row dicts, because a raw INSERT
# bypasses the ORM and therefore gets none of its Python-side behaviour.
# lumina 01a164b2 lost a whole run to the two consequences:
#
#   * ``id`` is ``Mapped[str]`` with ``default=lambda: str(uuid4())`` — a
#     PYTHON-side default that never reaches the DDL. Raw inserts left it
#     unset, and returning ``_cur.lastrowid`` handed the test sqlite's
#     integer rowid instead of the uuid the API routes by, so every
#     ``GET /birthdays/{ids[0]}`` after a seed returned 404 Not Found.
#   * ``created_at`` / ``updated_at`` are NOT NULL with Python-side defaults
#     too, so the insert failed outright. The repair LLM "fixed" that by
#     editing this conftest to ``setdefault`` those columns on every row —
#     table-blind, so seeding ``device_profiles`` (which has neither column)
#     then failed. At the time repair_node could not edit test files and
#     the regeneration node did not author acceptance suites, so the run had
#     no way out.
#
# Filling the gap here is what stops that: the helper supplies what the ORM
# would have supplied, per table, and returns the row's real identity.
_SEED_METHOD_SRC = """
    def seed(self, table, rows):
        \"\"\"Insert ``rows`` (a list of column→value dicts) into ``table`` in
        this test's own database, bypassing the API. Returns the new rows'
        primary keys. For a criterion's Given: data that already exists
        before the action under test.

        Columns the row omits are filled from the table's real schema the
        way the ORM would have: a text primary key gets a uuid, a NOT NULL
        timestamp gets now, and any other NOT NULL column with no database
        default gets a typed placeholder. Supplying the column yourself
        always wins.
        \"\"\"
        import datetime, json, sqlite3, uuid
        _db = getattr(self, "_acceptance_db", None)
        if not _db:
            raise RuntimeError(
                "client.seed needs a per-test database, and this conftest "
                "could not isolate one; arrange the data through the API.")
        _conn = sqlite3.connect(_db)
        _ids = []
        try:
            def _schema_dump():
                return "; ".join(
                    "%s(%s)" % (_t, ", ".join(
                        _c[1] for _c in _conn.execute(
                            "PRAGMA table_info(%s)" % _t)))
                    for (_t,) in _conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table' "
                        "AND name NOT LIKE 'sqlite_%'")
                )
            # (cid, name, type, notnull, dflt_value, pk)
            _info = list(_conn.execute("PRAGMA table_info(%s)" % table))
            if not _info:
                raise RuntimeError(
                    "client.seed: this test's database has no table %r. "
                    "It has: %s" % (table, _schema_dump()))
            _known = set(_c[1] for _c in _info)
            _pks = [_c for _c in _info if _c[5]]
            _pk = _pks[0] if len(_pks) == 1 else None
            for _row in rows:
                _row = dict(_row)
                _bad = sorted(_k for _k in _row if _k not in _known)
                if _bad:
                    raise RuntimeError(
                        "client.seed: table %r has no column(s) %s. Its real "
                        "columns are: %s. Seed the columns the app actually "
                        "defines." % (table, ", ".join(_bad),
                                      ", ".join(sorted(_known))))
                _now = datetime.datetime.now(datetime.timezone.utc).isoformat()
                for _c in _info:
                    _name, _type = _c[1], (_c[2] or "").upper()
                    _notnull, _dflt, _ispk = _c[3], _c[4], _c[5]
                    # Present, or the DATABASE itself fills it in.
                    if _name in _row or _dflt is not None:
                        continue
                    if not (_notnull or _ispk):
                        continue
                    if _ispk:
                        # An INTEGER PRIMARY KEY is sqlite's rowid alias and
                        # autoincrements; anything else is an app-generated
                        # identifier the ORM would have produced in Python.
                        if "INT" not in _type:
                            _row[_name] = str(uuid.uuid4())
                        continue
                    if "DATE" in _type or "TIME" in _type:
                        _row[_name] = _now
                    elif ("INT" in _type or "REAL" in _type
                          or "NUM" in _type or "DEC" in _type
                          or "FLOA" in _type or "DOUB" in _type):
                        _row[_name] = 0
                    elif "BLOB" in _type:
                        _row[_name] = b""
                    else:
                        _row[_name] = ""
                _cols = list(_row)
                _vals = []
                for _v in _row.values():
                    if isinstance(_v, (datetime.date, datetime.datetime)):
                        _v = _v.isoformat()
                    elif isinstance(_v, (dict, list)):
                        _v = json.dumps(_v)
                    _vals.append(_v)
                try:
                    _cur = _conn.execute(
                        "INSERT INTO %s (%s) VALUES (%s)"
                        % (table, ",".join(_cols), ",".join("?" * len(_cols))),
                        _vals,
                    )
                except sqlite3.Error as _exc:
                    raise RuntimeError(
                        "client.seed could not insert into %r: %s. This "
                        "test's database has: %s" % (table, _exc, _schema_dump())
                    ) from None
                # The row's identity as the APP sees it. sqlite's rowid is
                # not it when the primary key is a uuid string, and routing
                # a request by the rowid is a guaranteed 404.
                if _pk is not None and _pk[1] in _row:
                    _ids.append(_row[_pk[1]])
                else:
                    _ids.append(_cur.lastrowid)
            _conn.commit()
        finally:
            _conn.close()
        return _ids
"""


# Fresh-import helper inlined into the ISOLATED conftest. Re-pointing the DB env
# var is not enough on its own: apps routinely bind the engine at import time
# (``engine = create_engine(get_settings().database_url)``) and cache settings
# behind ``functools.lru_cache``. Once the app package is in ``sys.modules`` the
# env var is never re-read, so every test after the first would silently share
# test #1's database — the same shared-state failure the isolation exists to
# prevent. Dropping the app's modules before each build forces a genuine re-read.
_FRESH_IMPORT_SRC = '''\
def _purge_app_modules():
    """Drop the app's already-imported modules so it re-reads the DB env var."""
    import sys
    for _name in [
        _m for _m in list(sys.modules)
        if _m == _APP_ROOT_PKG or _m.startswith(_APP_ROOT_PKG + ".")
    ]:
        sys.modules.pop(_name, None)


def _build_app():
    """Import the app fresh and build it against the current environment."""
    import importlib
    _purge_app_modules()
    _obj = getattr(importlib.import_module(_APP_MODULE), _APP_SYMBOL)
    return _obj() if _APP_IS_FACTORY else _obj
'''


#: Method names a clock-like object exposes, mapped to what they return.
#: Matched case-insensitively against the discovered class's zero-arg
#: methods; the return annotation wins when present.
_CLOCK_DATE_HINTS = ("today", "date")
_CLOCK_DATETIME_HINTS = ("now", "utcnow", "timestamp")


#: Module-level function names that READ the clock. The second seam kind: an
#: app with no clock *dependency* almost always still funnels "what is today"
#: through one helper, and a module-level function is patchable by name —
#: which ``_CLOCK_ABSENT_RULE`` itself already calls legitimate ("patching
#: THAT module's ``date`` name … the module-level reference is a normal
#: attribute; the C type is not").
#:
#: Why this exists: discovery used to require a provider whose source text
#: contained "clock", so lumina's ``today_in_timezone`` —
#: ``server/app/services/timezone_service.py``, imported into
#: ``server/app/api/birthdays.py`` — was invisible. ``clock_available`` came
#: back False, ``_CLOCK_ABSENT_RULE`` told the generator that "not-runtime"
#: was "the correct answer and it is always available to you", and run 14
#: deferred 8 criteria across STORY-002 and STORY-004 on that instruction —
#: every ``not-runtime`` classification in the run. The model was right about
#: the HTTP surface (the API computes ``today`` internally and reads
#: ``feb29_policy`` from settings, so neither is a request parameter) and it
#: was obeying the prompt. A false negative in discovery became permanent
#: lost coverage, which is how a story that cannot seal looks from the inside.
_DATE_PROVIDER_NAME_RE = re.compile(
    r"^_?("
    r"(get_|current_|local_)?(today|now|utcnow|utc_now)"
    r"(_in_timezone|_in_tz|_date|_datetime|_time|_utc|_local)?"
    r"|current_(date|datetime|time)"
    r"|(date|datetime|time)_now"
    r")$",
    re.IGNORECASE,
)


def _module_date_provider_of(node: Any) -> "tuple[str, str]":
    """``(symbol, returns)`` for a module-level date-reading function.

    ``returns`` is "datetime" or "date", read off the return annotation and
    defaulting to "date" when absent. It matters: the stub must hand back the
    SAME type the real helper does, or the first arithmetic the app does with
    it raises instead of running — lumina's ``today_in_timezone`` is annotated
    ``-> datetime`` despite its name.

    Zero-argument and one-argument forms both qualify (a timezone-taking
    helper is the common shape); the stub converts the pinned instant into
    whatever timezone it is passed.
    """
    import ast

    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return "", ""
    if not _DATE_PROVIDER_NAME_RE.match(node.name or ""):
        return "", ""
    args = node.args
    if args.vararg or args.kwarg or len(args.posonlyargs) + len(args.args) > 2:
        return "", ""
    ann = getattr(node, "returns", None)
    if ann is None:
        # Unannotated: read the type off the body, then off the name. A stub
        # handing back a ``date`` where a ``datetime`` is expected breaks a
        # correct app.
        if _returns_formatted_value(node):
            return "", ""
        returns = _unannotated_return_kind(node)
    else:
        text = ""
        if isinstance(ann, ast.Name):
            text = ann.id
        elif isinstance(ann, ast.Attribute):
            text = ann.attr
        elif isinstance(ann, ast.Constant) and isinstance(ann.value, str):
            text = ann.value.rsplit(".", 1)[-1]
        returns = text.lower()
        # ``-> str`` / ``-> float`` is not something a pinned date or
        # datetime can stand in for.
        if returns not in ("date", "datetime"):
            return "", ""
    return node.name, returns


def _returns_formatted_value(node: Any) -> bool:
    """A body that hands back text or a number, not a date or datetime."""
    import ast

    for n in ast.walk(node):
        if not isinstance(n, ast.Return) or n.value is None:
            continue
        value = n.value
        if isinstance(value, ast.JoinedStr) or (
                isinstance(value, ast.Constant) and value.value is not None):
            return True
        if isinstance(value, ast.Call) and getattr(value.func, "attr", "") in (
                "isoformat", "strftime", "timestamp", "time", "time_ns",
                "monotonic", "toordinal"):
            return True
    return False


def _unannotated_return_kind(node: Any) -> str:
    import ast

    for n in ast.walk(node):
        if isinstance(n, ast.Return) and isinstance(n.value, ast.Call):
            attr = getattr(n.value.func, "attr", "")
            if attr in ("date", "today"):
                return "date"
            if attr in ("now", "utcnow"):
                return "datetime"
    name = node.name.lower()
    if "today" in name or name.endswith("date"):
        return "date"
    return "datetime" if ("now" in name or "time" in name) else "date"


def _date_provider_bindings(
    workspace_path: str, symbol: str, definer: str, *, max_files: int = 300,
    only_from_definer: bool = False,
) -> list[str]:
    """Every module that BINDS ``symbol``, the definer included.

    ``from x import today_in_timezone`` creates a new name in the importing
    module, so patching only the defining module leaves every call site
    pointing at the original function. Run 14's seam is exactly this shape:
    defined in ``services.timezone_service``, called in ``api.birthdays``.
    Patching one and not the other is a freeze that silently does nothing —
    the lumina-run-17/21/22 failure, where ``freeze_today`` appeared to
    succeed and the app kept real time.
    """
    import ast

    _skip = {"node_modules", ".venv", ".git", "__pycache__", "tests", "test"}
    found: list[str] = [definer]
    scanned = 0
    for root, dirs, files in os.walk(workspace_path):
        dirs[:] = [d for d in dirs if d not in _skip and not d.startswith(".")]
        for name in files:
            if not name.endswith(".py") or scanned >= max_files:
                continue
            scanned += 1
            path = os.path.join(root, name)
            try:
                with open(path, "r", encoding="utf-8", errors="replace") as fh:
                    text = fh.read()
            except OSError:
                continue
            if symbol not in text:
                continue
            module = os.path.relpath(
                path, workspace_path).replace(os.sep, ".")[:-3]
            if module == definer:
                continue
            try:
                tree = ast.parse(text)
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and any(
                    (a.asname or a.name) == symbol for a in node.names
                ) and (
                    not only_from_definer
                    or (node.module or "").rsplit(".", 1)[-1]
                    == definer.rsplit(".", 1)[-1]
                ):
                    found.append(module)
                    break
    return sorted(set(found))


def discover_clock_override(
    workspace_path: str, *, max_files: int = 200,
) -> Optional[dict[str, Any]]:
    """The app's injectable clock, so date-dependent criteria can be pinned.

    Two seam kinds, tried in this order:

    * ``kind="dependency"`` — a FastAPI dependency provider whose name
      mentions a clock. Overridden through ``app.dependency_overrides``.
      Returns ``{"kind", "module", "symbol", "date_methods",
      "datetime_methods"}``.
    * ``kind="module_symbol"`` — the module-level functions that read the
      clock (:data:`_DATE_PROVIDER_NAME_RE`). Each is overridden by
      ``setattr`` on every module that binds its name. Returns ``{"kind",
      "module", "symbol", "bindings", "returns", "seams"}``, the first four
      describing the primary seam.

    The dependency kind is preferred because an app that declares one means
    the seam; the module kind is the fallback that stops a date-dependent
    criterion being written off as unverifiable when a perfectly good patch
    target exists. Returns None only when neither is present — and only then
    is ``_CLOCK_ABSENT_RULE`` the truth.

    Exists because a criterion about dates is otherwise unverifiable except by
    accident of the calendar. lumina-run17-20260924-2351 generated a leap-day
    scenario that posted a 29 February birthday and asserted it appeared in
    ``/api/birthdays/upcoming`` — an endpoint with a 30-day window. In late
    September the record is correctly absent, ``next(...)`` raised
    StopIteration, and the harness spent its remaining rounds on a defect that
    did not exist. With the clock pinned to February the same criterion is
    provable, and the assertion means what it says.
    """
    import ast

    _skip = {"node_modules", ".venv", ".git", "__pycache__", "tests", "test"}
    scanned = 0
    for root, dirs, files in os.walk(workspace_path):
        dirs[:] = [d for d in dirs if d not in _skip and not d.startswith(".")]
        for name in files:
            if not name.endswith(".py") or scanned >= max_files:
                continue
            scanned += 1
            path = os.path.join(root, name)
            try:
                with open(path, "r", encoding="utf-8", errors="replace") as fh:
                    text = fh.read()
            except OSError:
                continue
            if "clock" not in text.lower():
                continue
            try:
                tree = ast.parse(text)
            except SyntaxError:
                continue
            for node in tree.body:
                name, cls = _clock_provider_of(node)
                if not name or not cls:
                    continue
                methods = _clock_methods(workspace_path, cls)
                if not methods[0] and not methods[1]:
                    continue
                node = type("_N", (), {"name": name})()
                module = os.path.relpath(
                    path, workspace_path).replace(os.sep, ".")[:-3]
                return {
                    "kind": "dependency",
                    "module": module, "symbol": node.name,
                    "date_methods": methods[0],
                    "datetime_methods": methods[1],
                }
    return _discover_module_clock(workspace_path, max_files=max_files)


def _discover_module_clock(
    workspace_path: str, *, max_files: int = 200,
) -> Optional[dict[str, Any]]:
    """The ``module_symbol`` seam: the module-level functions that READ the clock.

    Walked separately from the dependency scan because that one short-circuits
    on ``"clock" not in text.lower()`` — the very filter that hid run 14's
    seam. This scan keys on the FUNCTION NAME instead, so a helper called
    ``today_in_timezone`` is found whether or not the word "clock" appears
    anywhere in the file.

    Every function that reads the clock is a seam; a helper that only calls
    another one is left alone, so whatever it does with the value — converting
    it into the caller's timezone — stays real. lumina 01a23d2a: the pick was
    the single most-imported name, ``local_today(tz)``, which merely converts
    ``clock.now()`` (called through its module, so it had no importers).
    Pinning it returned one date for every timezone and no timezone criterion
    could pass.
    """
    import ast

    from harness.test_hygiene import datetime_bindings

    _skip = {"node_modules", ".venv", ".git", "__pycache__", "tests", "test"}
    found: list[dict[str, Any]] = []
    scanned = 0
    for root, dirs, files in sorted(os.walk(workspace_path)):
        dirs[:] = [d for d in dirs if d not in _skip and not d.startswith(".")]
        for name in sorted(files):
            if not name.endswith(".py") or scanned >= max_files:
                continue
            scanned += 1
            path = os.path.join(root, name)
            try:
                with open(path, "r", encoding="utf-8", errors="replace") as fh:
                    text = fh.read()
            except OSError:
                continue
            try:
                tree = ast.parse(text)
            except SyntaxError:
                continue
            module = os.path.relpath(
                path, workspace_path).replace(os.sep, ".")[:-3]
            modules, classes = datetime_bindings(tree)
            for node in tree.body:
                symbol, returns = _module_date_provider_of(node)
                if not symbol:
                    continue
                found.append({
                    "module": module, "symbol": symbol, "returns": returns,
                    "node": node, "datetime_modules": modules,
                    "datetime_classes": classes,
                })
    if not found:
        return None

    names = {c["symbol"] for c in found}
    seams = [
        c for c in found
        if _reads_wall_clock(c) or not _derives_from(c, names - {c["symbol"]})
    ]
    seams = seams or found
    definers: dict[str, int] = {}
    for c in seams:
        definers[c["symbol"]] = definers.get(c["symbol"], 0) + 1
    rendered = [{
        "module": c["module"], "symbol": c["symbol"], "returns": c["returns"],
        "bindings": _date_provider_bindings(
            workspace_path, c["symbol"], c["module"],
            # Two modules defining one name: only importers of THIS one.
            only_from_definer=definers[c["symbol"]] > 1,
        ),
    } for c in seams]
    # The one named in logs and repair advice: the clock module if the app
    # has one, else the helper the most call sites import.
    primary = max(rendered, key=lambda c: (
        "clock" in c["module"].rsplit(".", 1)[-1].lower(),
        len(c["bindings"]),
    ))
    return {"kind": "module_symbol", **primary, "seams": rendered}


def _reads_wall_clock(candidate: dict[str, Any]) -> bool:
    """The function itself asks the standard library what time it is."""
    import ast

    modules = candidate["datetime_modules"]
    classes = candidate["datetime_classes"]
    for node in ast.walk(candidate["node"]):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        if not isinstance(fn, ast.Attribute):
            continue
        owner = fn.value
        if isinstance(owner, ast.Name):
            cls = classes.get(owner.id, "")
        elif (isinstance(owner, ast.Attribute)
                and isinstance(owner.value, ast.Name)
                and owner.value.id in modules):
            cls = owner.attr
        else:
            continue
        if cls in ("date", "datetime") and fn.attr in ("now", "utcnow", "today"):
            return True
    return False


def _derives_from(candidate: dict[str, Any], other_names: set[str]) -> bool:
    """The function gets its time from another clock function."""
    import ast

    for node in ast.walk(candidate["node"]):
        if isinstance(node, ast.Call):
            fn = node.func
            if (getattr(fn, "id", "") or getattr(fn, "attr", "")) in other_names:
                return True
    return False


def _clock_provider_of(node: Any) -> "tuple[str, str]":
    """``(symbol, clock_class)`` for a module-level clock provider, else ("","").

    Three shapes, because an app may write any of them — and may CHANGE which
    one mid-run. lumina-run18-20260925-0748 refactored
    ``def get_clock() -> Clock`` into ``get_clock: _ClockProvider = ...`` so the
    dependency key would survive the conftest's module purging; discovery saw
    only the ``def`` form, lost the clock, and the conftest it then re-rendered
    withdrew ``freeze_today`` from under tests already written against it.

      * ``def get_clock() -> Clock``            — a plain provider function
      * ``get_clock: _ClockProvider = <expr>``  — a callable instance, whose
        ``__call__`` return type names the clock
      * ``get_clock = _ClockProvider()``        — the same, unannotated
    """
    import ast

    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        if "clock" not in node.name.lower() or node.args.args:
            return "", ""
        if isinstance(node.returns, ast.Name):
            return node.name, node.returns.id
        for sub in ast.walk(node):
            if isinstance(sub, ast.Return) and isinstance(sub.value, ast.Call) \
                    and isinstance(sub.value.func, ast.Name):
                return node.name, sub.value.func.id
        return "", ""

    target = ""
    ann = ""
    value = None
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        target = node.target.id
        ann = getattr(node.annotation, "id", "") or ""
        value = node.value
    elif isinstance(node, ast.Assign) and len(node.targets) == 1 \
            and isinstance(node.targets[0], ast.Name):
        target = node.targets[0].id
        value = node.value
    if not target or "clock" not in target.lower():
        return "", ""
    cls = ann
    if not cls and isinstance(value, ast.Call) \
            and isinstance(value.func, ast.Name):
        cls = value.func.id
    return (target, cls) if cls else ("", "")


def _clock_methods(
    workspace_path: str, class_name: str, *, max_files: int = 200,
) -> "tuple[list[str], list[str]]":
    """``(date_methods, datetime_methods)`` of ``class_name``, by annotation
    then by name. A method taking arguments is skipped: the frozen stub
    replaces zero-arg accessors only."""
    import ast

    _skip = {"node_modules", ".venv", ".git", "__pycache__"}
    scanned = 0
    for root, dirs, files in os.walk(workspace_path):
        dirs[:] = [d for d in dirs if d not in _skip and not d.startswith(".")]
        for name in files:
            if not name.endswith(".py") or scanned >= max_files:
                continue
            scanned += 1
            try:
                with open(os.path.join(root, name), "r",
                          encoding="utf-8", errors="replace") as fh:
                    tree = ast.parse(fh.read())
            except (OSError, SyntaxError):
                continue
            for node in ast.walk(tree):
                if not isinstance(node, ast.ClassDef) or node.name != class_name:
                    continue
                # A callable PROVIDER is not the clock: follow __call__'s
                # return annotation to the class that actually has the
                # accessors (lumina-run18's _ClockProvider -> Clock).
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                            and item.name == "__call__":
                        returned = getattr(item.returns, "id", "")
                        if returned and returned != class_name:
                            return _clock_methods(
                                workspace_path, returned, max_files=max_files)
                dates: list[str] = []
                stamps: list[str] = []
                for item in node.body:
                    if not isinstance(item, (ast.FunctionDef,
                                             ast.AsyncFunctionDef)):
                        continue
                    args = [a.arg for a in item.args.args
                            if a.arg not in ("self", "cls")]
                    if args or item.name.startswith("_"):
                        continue
                    ann = getattr(item.returns, "id", "") or getattr(
                        item.returns, "attr", "")
                    low = item.name.lower()
                    if ann == "datetime" or (
                            not ann and any(h in low
                                            for h in _CLOCK_DATETIME_HINTS)):
                        stamps.append(item.name)
                    elif ann == "date" or any(h in low
                                              for h in _CLOCK_DATE_HINTS):
                        dates.append(item.name)
                return dates, stamps
    return [], []


#: Shared by both seam kinds. What is pinned is an INSTANT: a reader asked for
#: a timezone converts it, exactly as the real one would.
_FROZEN_ZONE_SRC = (
    "import datetime as _dt\n"
    "import importlib as _importlib\n"
    "import zoneinfo as _zoneinfo\n\n\n"
    "def _pinned_zone(args, kwargs):\n"
    '    """The timezone a clock reader was asked for, else UTC."""\n'
    "    for value in (*args, *kwargs.values()):\n"
    "        if isinstance(value, _dt.tzinfo):\n"
    "            return value\n"
    "        if isinstance(value, str):\n"
    "            try:\n"
    "                return _zoneinfo.ZoneInfo(value)\n"
    "            except (KeyError, ValueError, OSError):\n"
    "                continue\n"
    "    return _dt.timezone.utc\n\n\n"
    "def _noon(d, tz):\n"
    "    if isinstance(tz, str):\n"
    "        tz = _zoneinfo.ZoneInfo(tz)\n"
    "    return _dt.datetime.combine(\n"
    "        d, _dt.time(12, 0), tzinfo=tz or _dt.timezone.utc)\n\n\n"
    "def _aware(instant):\n"
    "    if instant.tzinfo is None:\n"
    "        return instant.replace(tzinfo=_dt.timezone.utc)\n"
    "    return instant\n\n\n"
)

#: ``freeze_today`` is ``freeze_now`` at noon in the named zone, for both seam
#: kinds. The zone is explicit because "today" is a date only once someone
#: says whose.
_FREEZE_TODAY_SRC = (
    "\n    def freeze_today(self, d, tz=None):\n"
    '        """Make it noon on date ``d`` in timezone ``tz`` (UTC if omitted).\n\n'
    "        Use this for any criterion whose outcome depends on today's\n"
    "        date — a leap-day rule, a rolling window, an age, an expiry.\n"
    "        Without it such a criterion only passes on the right\n"
    "        calendar day.\n"
    '        """\n'
    "        self.freeze_now(_noon(d, tz))\n"
)

_FREEZE_NOW_DOC = (
    "\n    def freeze_now(self, instant):\n"
    '        """Pin the app\'s clock to ``instant`` (UTC if it has no zone).\n\n'
    "        The app converts it into whatever timezone it works in, so a\n"
    "        timezone criterion can be stated exactly.\n"
    '        """\n'
)


def _render_frozen_clock(clock: Optional[dict[str, Any]]) -> tuple[str, str]:
    """``(module_level_src, client_method_src)`` for the clock freeze, or
    ``("", "")`` when the app exposes no injectable clock.

    The freeze hangs off the CLIENT (``client.freeze_today(d, tz)``,
    ``client.freeze_now(instant)``) rather than a separate fixture because the
    app object lives inside the ``client`` fixture's scope — a sibling fixture
    could not reach its ``dependency_overrides``.
    """
    if not clock:
        return "", ""
    if str(clock.get("kind") or "dependency") == "module_symbol":
        return _render_module_clock(clock)
    date_methods = list(clock.get("date_methods") or [])
    stamp_methods = list(clock.get("datetime_methods") or [])
    if not date_methods and not stamp_methods:
        return "", ""
    body = ["class _FrozenClock:",
            "    def __init__(self, instant):",
            "        self._instant = instant"]
    for m in date_methods:
        body.append(f"    def {m}(self, *args, **kwargs):")
        body.append("        return self._instant.astimezone(")
        body.append("            _pinned_zone(args, kwargs)).date()")
    for m in stamp_methods:
        body.append(f"    def {m}(self, *args, **kwargs):")
        body.append("        return self._instant.astimezone(")
        body.append("            _pinned_zone(args, kwargs))")
    # NOTE the dependency is NOT imported here. The client fixture purges
    # every app module and re-imports the application for database
    # isolation, so a symbol bound at conftest-import time is a DIFFERENT
    # object from the one the rebuilt app depends on — and
    # dependency_overrides is keyed by function identity, so the override
    # silently matches nothing.
    #
    # That is what made lumina runs 17, 21 and 22 report "the endpoint
    # returns an empty birthdays list instead of the seeded birthdays":
    # freeze_today appeared to succeed, the app kept the real clock, and
    # records seeded around the frozen date fell outside the live 30-day
    # window. Run 18's model even diagnosed it from the production side,
    # refactoring get_clock into a sys.modules-pinned instance "so its
    # identity survives module purging by test fixtures" — a workaround for
    # a harness defect that the application should never have had to carry.
    module_src = (
        _FROZEN_ZONE_SRC
        + f"_CLOCK_MODULE = {clock['module']!r}\n"
        f"_CLOCK_SYMBOL = {clock['symbol']!r}\n\n\n"
        "def _clock_dependency():\n"
        '    """The clock dependency object the CURRENT app is using.\n\n'
        "    Resolved on every call: the client fixture re-imports the app,\n"
        "    so the identity that dependency_overrides must key on changes\n"
        "    with it.\n"
        '    """\n'
        "    _mod = _importlib.import_module(_CLOCK_MODULE)\n"
        "    try:\n"
        "        return getattr(_mod, _CLOCK_SYMBOL)\n"
        "    except AttributeError:  # pragma: no cover - app moved the seam\n"
        "        raise AssertionError(\n"
        "            f'{_CLOCK_MODULE}.{_CLOCK_SYMBOL} no longer exists, so '\n"
        "            'the clock cannot be pinned. Fix the test or the app '\n"
        "            'rather than letting the freeze do nothing.') from None\n\n\n"
        + "\n".join(body) + "\n\n\n"
    )
    method_src = (
        _FREEZE_NOW_DOC
        + "        _instant = _aware(instant)\n"
        "        _dep = _clock_dependency()\n"
        "        self.app.dependency_overrides[_dep] = (\n"
        "            lambda: _FrozenClock(_instant))\n"
        "        # A freeze that matches nothing is worse than no freeze: the\n"
        "        # test reads as pinned while the app keeps real time.\n"
        "        assert _dep in self.app.dependency_overrides, (\n"
        "            'freeze_now could not install its clock override')\n"
        + _FREEZE_TODAY_SRC
    )
    return module_src, method_src


def _render_module_clock(clock: dict[str, Any]) -> tuple[str, str]:
    """``(module_level_src, client_method_src)`` for the ``module_symbol`` seam.

    Patches each clock reader on every module that binds it, resolved at CALL
    time rather than at conftest import. That timing is not a detail: the
    client fixture purges app modules from ``sys.modules`` and re-imports the
    application for database isolation, so a module object captured when the
    conftest loaded is a different object from the one the rebuilt app is
    using, and a ``setattr`` on it reaches nothing. The dependency-kind
    renderer carries the same warning for the same reason — runs 17, 21 and 22
    were all lost to a freeze that appeared to work.

    Each stub returns the SAME type the real reader is annotated with: a
    ``-> datetime`` helper replaced by something handing back a ``date`` makes
    the app's own arithmetic raise, which looks like a production bug and is
    not one.

    No restore: every test gets a freshly re-imported app, so the patch cannot
    outlive the test that set it. A freeze that reached NO binding raises
    instead of passing quietly — a test that reads as pinned while the app
    keeps real time is the failure this whole seam exists to prevent.
    """
    seams = [
        (str(c.get("symbol") or ""),
         str(c.get("returns") or "date") == "datetime",
         [str(b) for b in (c.get("bindings") or []) if b])
        # A discovery remembered from an older run has no ``seams``.
        for c in (clock.get("seams") or [clock])
    ]
    seams = [s for s in seams if s[0] and s[2]]
    if not seams:
        return "", ""
    module_src = (
        _FROZEN_ZONE_SRC
        + "#: (function, returns a datetime, modules that bind it)\n"
        f"_CLOCK_SEAMS = {seams!r}\n\n\n"
        "def _frozen_reader(instant, returns_datetime, real):\n"
        "    # A reader that returns a datetime without a zone keeps doing so:\n"
        "    # the app cannot compare one with a zone against one without.\n"
        "    naive = False\n"
        "    if returns_datetime:\n"
        "        try:\n"
        "            naive = real().tzinfo is None\n"
        "        except Exception:  # it takes arguments, or is not callable bare\n"
        "            pass\n\n"
        "    def _read(*args, **kwargs):\n"
        "        value = instant.astimezone(_pinned_zone(args, kwargs))\n"
        "        if not returns_datetime:\n"
        "            return value.date()\n"
        "        return value.replace(tzinfo=None) if naive else value\n"
        "    return _read\n\n\n"
    )
    method_src = (
        _FREEZE_NOW_DOC
        + "        _instant = _aware(instant)\n"
        "        _patched = []\n"
        "        for _symbol, _is_datetime, _bindings in _CLOCK_SEAMS:\n"
        "            for _name in _bindings:\n"
        "                try:\n"
        "                    _mod = _importlib.import_module(_name)\n"
        "                except ImportError:\n"
        "                    continue\n"
        "                if not hasattr(_mod, _symbol):\n"
        "                    continue\n"
        "                setattr(_mod, _symbol, _frozen_reader(\n"
        "                    _instant, _is_datetime, getattr(_mod, _symbol)))\n"
        "                _patched.append(f'{_name}.{_symbol}')\n"
        "        # A freeze that matches nothing is worse than no freeze: the\n"
        "        # test reads as pinned while the app keeps real time.\n"
        "        assert _patched, (\n"
        "            f'freeze_now patched nothing: expected one of {_CLOCK_SEAMS}')\n"
        + _FREEZE_TODAY_SRC
    )
    return module_src, method_src


def render_acceptance_conftest(
    discovery: dict[str, str],
    *,
    db_env_var: Optional[str] = None,
    db_value_kind: str = DB_VALUE_PATH,
    seed: bool = False,
    clock: Optional[dict[str, Any]] = None,
    auth: Optional[AuthContract] = None,
) -> str:
    """Render a pytest ``conftest.py`` providing the ``client`` fixture.

    Builds a FastAPI ``TestClient`` from the discovered app (factory or
    singleton). When ``db_env_var`` is known, each test gets a FRESH isolated
    SQLite database: the env var is pointed at a per-test temp file and the app's
    modules are dropped from ``sys.modules`` before it is imported, so the app
    genuinely migrates a clean DB even when it binds its engine at import time.
    ``db_value_kind`` says whether the app wants a bare path (:data:`DB_VALUE_PATH`)
    or a SQLAlchemy URL (:data:`DB_VALUE_URL`) in that var.

    Isolation is what lets "empty state" and mutation criteria verify
    deterministically, and it is also the only mode that can apply a seed (a known
    DB path). When ``seed`` is set, a sibling ``seed.json`` is inserted into the
    migrated schema after app startup. Without isolation the fixture still yields a
    client, and the scenario generator MUST be told the DB is shared (see
    :func:`build_system_prompt`) so it never asserts on collection totals. Any
    build/seed failure surfaces as a fixture error, which the run engine defers —
    never a false acceptance failure.

    When ``auth`` is given the conftest OWNS the credential: it sets the app's
    credential env var before the app is imported, the ``client`` carries the
    matching header on every request, and ``client.anonymous()`` is the same
    app with none (for a missing-credential criterion). A scenario therefore
    never has to know, or guess, what the credential is.
    """
    module = discovery["module"]
    symbol = discovery["symbol"]
    kind = discovery.get("kind", "factory")
    build = f"{symbol}()" if kind == "factory" else symbol
    seed = seed and bool(db_env_var)  # seeding needs a known (isolated) DB path

    docstring = (
        f'"""{GENERATED_CONFTEST_MARKER}. Provides the in-process\n'
        '`client` fixture the integration acceptance tests use."""\n\n'
    )
    # Import only what each mode actually uses — a conftest carrying unused
    # ``shutil``/``tempfile`` imports is what made the missing isolation on lumina
    # session 01a079dc look intentional for nine repair rounds.
    imports = ""
    if db_env_var:
        imports += "import os\nimport shutil\nimport tempfile\n"
    elif auth:
        imports += "import os\n"
    imports += "import pytest\nfrom fastapi.testclient import TestClient\n\n"
    if auth:
        # BEFORE the app is imported: settings read the environment when their
        # module is imported, and the non-isolated variant imports at the
        # bottom of this block.
        imports += (
            f"_ACCEPTANCE_AUTH_ENV = {auth.env_var!r}\n"
            f"_ACCEPTANCE_AUTH_HEADER = {auth.header!r}\n"
            f"_ACCEPTANCE_AUTH_SCHEME = {auth.scheme!r}\n"
            f"_ACCEPTANCE_CREDENTIAL = {ACCEPTANCE_CREDENTIAL!r}\n"
            "os.environ[_ACCEPTANCE_AUTH_ENV] = _ACCEPTANCE_CREDENTIAL\n\n"
        )
    if db_env_var:
        # NO module-level app import: it would bind the engine to the real
        # database before the fixture ever re-points the env var.
        imports += (
            f"_APP_MODULE = {module!r}\n"
            f"_APP_SYMBOL = {symbol!r}\n"
            f"_APP_IS_FACTORY = {kind == 'factory'!r}\n"
            f"_APP_ROOT_PKG = {module.split('.')[0]!r}\n"
        )
    else:
        imports += f"from {module} import {symbol}\n"

    clock_module_src, clock_method_src = _render_frozen_clock(clock)
    header = (
        docstring
        + imports
        + clock_module_src
        + "\n"
        # A loopback base URL WITH a port so apps that harden the bind/Host (e.g.
        # a "loopback + port required" NFR) accept the in-process test requests.
        + f"_ACCEPTANCE_BASE_URL = {_ACCEPTANCE_BASE_URL!r}\n\n\n"
        # Drop caller-supplied Host/Origin so the loopback base_url always wins —
        # a generated test that sets its own Host must not defeat a loopback/CORS
        # policy. Deterministic; does not depend on the model omitting headers.
        + "class _Client(TestClient):\n"
        "    def request(self, method, url, **kwargs):\n"
        "        _h = kwargs.get('headers')\n"
        "        if _h:\n"
        "            kwargs['headers'] = {k: v for k, v in dict(_h).items()\n"
        "                                 if k.lower() not in ('host', 'origin')}\n"
        "        return super().request(method, url, **kwargs)\n"
        + clock_method_src
        + (_ANONYMOUS_METHOD_SRC if auth else "")
        + _SEED_METHOD_SRC
        + "\n\n"
    )
    def _auth_line(indent: str) -> str:
        """The credential every request carries unless the test passes its own."""
        if not auth:
            return ""
        return (
            f"{indent}c.headers[_ACCEPTANCE_AUTH_HEADER] = (\n"
            f"{indent}    _ACCEPTANCE_AUTH_SCHEME + _ACCEPTANCE_CREDENTIAL)\n"
        )
    if db_env_var:
        header += _FRESH_IMPORT_SRC + "\n\n"
    if seed:
        header += _SEED_APPLIER_SRC + "\n\n"

    if db_env_var:
        seed_call = "            _apply_seed(_db)\n" if seed else ""
        # URL-shaped settings need a DSN, not a bare path. ``sqlite:///`` + an
        # absolute path yields the four-slash absolute form SQLAlchemy expects.
        db_value = (
            "'sqlite:///' + _db" if db_value_kind == DB_VALUE_URL else "_db"
        )
        # A fresh temp DIRECTORY (not just a temp file): apps commonly harden the
        # DB's parent dir (chmod 0700) on startup, which fails against the shared
        # system temp root. A per-test dir gives them their own directory to lock.
        return header + (
            "@pytest.fixture\n"
            "def client():\n"
            "    # Isolate each test with a fresh temp database so mutation and\n"
            "    # empty-state criteria are deterministic.\n"
            "    _dir = tempfile.mkdtemp(prefix='acc_')\n"
            "    _db = os.path.join(_dir, 'acceptance.db')\n"
            f"    _prev = os.environ.get({db_env_var!r})\n"
            f"    os.environ[{db_env_var!r}] = {db_value}\n"
            "    try:\n"
            "        app = _build_app()\n"
            "        with _Client(app, base_url=_ACCEPTANCE_BASE_URL, raise_server_exceptions=False) as c:\n"
            "            c._acceptance_db = _db\n"
            f"{_auth_line('            ')}"
            f"{seed_call}"
            "            yield c\n"
            "    finally:\n"
            "        if _prev is None:\n"
            f"            os.environ.pop({db_env_var!r}, None)\n"
            "        else:\n"
            f"            os.environ[{db_env_var!r}] = _prev\n"
            "        shutil.rmtree(_dir, ignore_errors=True)\n"
        )

    return header + (
        "@pytest.fixture\n"
        "def client():\n"
        f"    app = {build}\n"
        "    with _Client(app, base_url=_ACCEPTANCE_BASE_URL, raise_server_exceptions=False) as c:\n"
        + _auth_line("        ")
        + "        yield c\n"
    )


def gather_story_acceptance_context(
    workspace_path: str,
    story_key: str,
    *,
    stack: Optional[dict[str, Any]] = None,
    excerpt_chars: int = 6000,
    suite_dir: Optional[str] = None,
) -> Optional[StoryAcceptanceContext]:
    """Assemble the :class:`StoryAcceptanceContext` for one story.

    ``suite_dir`` is the generated suite's directory; when given, notes on
    scenarios earlier ruled wrong (:func:`load_scenario_feedback`) are loaded.

    Pulls the story + AC prose from the shared story DB, discovers routes, and
    reads data-model / architecture excerpts. Returns None when the story can't
    be located (caller decides how to surface that).
    """
    from harness import story_state  # lazy — DB layer

    try:
        app = story_state.app_name_for_workspace(workspace_path)
        conn = story_state.open_story_db(workspace_path=workspace_path)
    except Exception as exc:  # noqa: BLE001
        logger.warning("[acceptance_gen] could not open story DB: %s", exc)
        return None
    try:
        story = None
        for s in story_state.list_stories(conn, app):
            if s.get("story_key") == story_key:
                story = s
                break
        if story is None:
            logger.warning("[acceptance_gen] story %s not found in %s", story_key, app)
            return None
        acs = story_state.list_acceptance_criteria(conn, app, story["id"])
        # A criterion checked by hand (ADR-0017) gets no scenario, so no
        # repair is ever spent on one.
        ac_rows = [{"ac_key": a.get("ac_key"), "text": a.get("text", "")}
                   for a in acs if a.get("ac_key") and not a.get("manual")]
        by_hand = [str(a.get("text") or "") for a in acs if a.get("manual")]
    finally:
        try:
            conn.close()
        except Exception:  # noqa: BLE001
            pass

    _routes = discover_routes(workspace_path)
    from harness import layering

    return StoryAcceptanceContext(
        layer_note=layering.acceptance_note(
            layering.layer_of_story(workspace_path, story_key)),
        story_key=story_key,
        title=story.get("title", story_key),
        description=story.get("description", "") or "",
        acceptance_criteria=ac_rows,
        criteria_as_specified=_with_hand_note(
            _story_criteria_text(workspace_path, story_key), by_hand),
        routes=_routes,
        response_models={
            # Declared models first; literals fill only the endpoints that
            # declare no shape, so a declared model is never overridden.
            **discover_route_response_literals(workspace_path),
            **discover_response_models(workspace_path),
        },
        db_tables=discover_db_tables(workspace_path),
        scenario_feedback=load_scenario_feedback(suite_dir) if suite_dir else {},
        cross_cutting_rules=_cross_cutting_rules(workspace_path),
        data_model_excerpt=_read_excerpt(workspace_path, "docs/SPEC_DATA_MODEL.md", max_chars=excerpt_chars),
        # Section-selected, NOT head-truncated: the sections an assertion
        # depends on (contracts, error envelope, security matrix) sit at the
        # END of this document and a head read never reached them. See
        # architecture_contract_excerpt.
        architecture_excerpt=architecture_contract_excerpt(
            workspace_path,
            routes=[str(r.get("path", "")) for r in _routes],
        ),
        api_contract=api_contract.block_in_workspace(workspace_path),
        stack=dict(stack or {}),
    )


# ---------------------------------------------------------------------------
# LLM seed-data generator (ADR-0006 Phase 0)
# ---------------------------------------------------------------------------
#
# The Phase-3 ``test_data_gen.fallback_seed`` emits a single ``_teane_test_meta``
# stub row — useless for exercising an acceptance criterion. This produces
# schema-typed rows grounded in the workspace's ACTUAL ``CREATE TABLE`` DDL (not
# a spec doc, which may be absent — lumina has no SPEC_DATA_MODEL.md), tagged
# with ``_verifies`` so a scenario can find the row that supports its criterion.
# Output is the same ``{"tables": {...}}`` shape ``apply_seed_to_sqlite`` expects.

_DEFAULT_MAX_SEED_ROWS_PER_TABLE = 20

_CREATE_TABLE_RE = re.compile(
    r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?"
    r"[\"'`]?([A-Za-z_]\w*)[\"'`]?\s*\((.*?)\)\s*;",
    re.IGNORECASE | re.DOTALL,
)


@dataclass
class SeedContext:
    """Grounding for the seed generator: real schema + the ACs to exercise."""

    flow_kind: str = ""
    table_schemas: list[dict[str, str]] = field(default_factory=list)
    """Each item: ``{"table": "contacts", "ddl": "CREATE TABLE contacts (...);"}``."""
    data_model_excerpt: str = ""
    stories: list[dict[str, Any]] = field(default_factory=list)
    """Each: ``{"story_key", "title", "acceptance_criteria": [{"ac_key","text"}]}``."""

    def table_names(self) -> set[str]:
        return {t.get("table", "") for t in self.table_schemas if t.get("table")}

    def ac_keys(self) -> set[str]:
        out: set[str] = set()
        for s in self.stories:
            for a in s.get("acceptance_criteria", []):
                if a.get("ac_key"):
                    out.add(a["ac_key"])
        return out


@dataclass
class SeedGenResult:
    seed: dict[str, Any] = field(default_factory=lambda: {"tables": {}})
    budget_remaining_usd: float = 0.0
    dropped: list[dict[str, str]] = field(default_factory=list)
    source: str = "llm"

    def row_count(self) -> int:
        return sum(len(rows) for rows in self.seed.get("tables", {}).values())


_SEED_SYSTEM_PROMPT = """\
You generate realistic SEED DATA for acceptance tests of a web app.

You are given the app's real CREATE TABLE schema and the acceptance criteria the
seed must help exercise. Produce rows that make those criteria checkable — e.g. a
contact whose birthday is a few days away for a "countdown" criterion, a row to
edit, a row to delete.

Rules:
- Emit ONLY tables and columns that exist in the given schema. Match column types
  and honour NOT NULL / constraints (dates as ISO 'YYYY-MM-DD', etc.).
- Omit auto-increment primary keys unless a criterion needs a specific id.
- Tag a row with "_verifies": "STORY-N.AC-M" when it exists to support that
  criterion. "_verifies" is stripped before INSERT — never a real column.
- Realistic, varied values. Enough rows to exercise the criteria; do not pad.
- No SQL, no prose, no markdown fences.

Return STRICT JSON exactly:
{ "tables": { "<table>": [ { "<col>": <value>, "_verifies": "STORY-N.AC-M" }, ... ] } }\
"""


def build_seed_prompt(ctx: SeedContext, *, max_rows: int) -> str:
    ddl = "\n\n".join(t.get("ddl", "") for t in ctx.table_schemas) or "(no CREATE TABLE found)"
    ac_lines = []
    for s in ctx.stories:
        for a in s.get("acceptance_criteria", []):
            if a.get("ac_key"):
                ac_lines.append(f"- {a['ac_key']}: {a.get('text', '').strip()}")
    acs = "\n".join(ac_lines) or "- (no acceptance criteria found)"
    parts = [
        "## Schema (authoritative — emit only these tables/columns)",
        ddl,
        "",
        "## Acceptance criteria the seed should help exercise",
        acs,
    ]
    if ctx.data_model_excerpt.strip():
        parts += ["", "## Data model notes", ctx.data_model_excerpt.strip()]
    parts += ["", f"At most {max_rows} rows per table. Produce the JSON now."]
    return "\n".join(parts)


async def generate_seed_data_llm(
    ctx: SeedContext,
    *,
    gateway: Any,
    budget_remaining_usd: float,
    config: Optional[dict[str, Any]] = None,
) -> SeedGenResult:
    """Generate + validate schema-typed seed rows via the LLM. Fail-soft."""
    config = config or {}
    max_rows = int(config.get("max_seed_rows_per_table", _DEFAULT_MAX_SEED_ROWS_PER_TABLE))

    from harness.gateway import NodeRole  # lazy
    from harness.trust import strip_code_fences

    messages = [
        {"role": "system", "content": _SEED_SYSTEM_PROMPT},
        {"role": "user", "content": build_seed_prompt(ctx, max_rows=max_rows)},
    ]
    try:
        response, new_budget = await gateway.dispatch(
            messages=messages,
            role=NodeRole.PLANNING,
            budget_remaining_usd=budget_remaining_usd,
            cache_family="acceptance:seed_gen",
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("[acceptance_gen] seed dispatch failed: %s", exc)
        return SeedGenResult(budget_remaining_usd=budget_remaining_usd, source="llm")

    raw = strip_code_fences(getattr(response, "content", "") or "")
    try:
        data = json.loads(raw)
    except (ValueError, json.JSONDecodeError) as exc:
        logger.warning("[acceptance_gen] seed non-JSON response: %s", exc)
        return SeedGenResult(budget_remaining_usd=new_budget, source="llm")

    seed, dropped = validate_seed(data, ctx, max_rows=max_rows)
    return SeedGenResult(seed=seed, budget_remaining_usd=new_budget, dropped=dropped, source="llm")


def validate_seed(
    data: Any, ctx: SeedContext, *, max_rows: int,
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    """Sanitise LLM seed output against the real schema.

    Drops unknown tables, empty tables, and rows with no real (non-``_``) column;
    caps rows per table; keeps only ``{"tables": {...}}``. Never raises.
    """
    from harness.test_data_gen import _validate_seed_shape

    dropped: list[dict[str, str]] = []
    tables_out: dict[str, list[dict[str, Any]]] = {}
    known = ctx.table_names()

    raw_tables = data.get("tables") if isinstance(data, dict) else None
    if not isinstance(raw_tables, dict):
        return {"tables": {}}, [{"table": "*", "reason": "no tables object"}]

    for name, rows in raw_tables.items():
        if not isinstance(name, str) or not name:
            continue
        if known and name not in known:
            dropped.append({"table": name, "reason": "not in schema"})
            continue
        if not isinstance(rows, list):
            dropped.append({"table": name, "reason": "rows not a list"})
            continue
        kept_rows: list[dict[str, Any]] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            real_cols = [k for k in row if not k.startswith("_")]
            if not real_cols:
                dropped.append({"table": name, "reason": "row has no real column"})
                continue
            kept_rows.append(row)
            if len(kept_rows) >= max_rows:
                break
        if kept_rows:
            tables_out[name] = kept_rows
        else:
            dropped.append({"table": name, "reason": "no valid rows"})

    seed = {"tables": tables_out}
    try:
        _validate_seed_shape(seed)
    except ValueError:
        return {"tables": {}}, dropped + [{"table": "*", "reason": "failed shape validation"}]
    return seed, dropped


def discover_table_schemas(
    workspace_path: str, *, max_files: int = 300,
) -> list[dict[str, str]]:
    """Best-effort ``CREATE TABLE`` extraction from .py/.sql across the workspace.

    Returns ``[{"table": name, "ddl": "<full CREATE TABLE ...;>"}]``. The DDL is
    authoritative schema grounding — better than a spec doc, which may be absent.
    """
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    scanned = 0
    for root, _dirs, files in os.walk(workspace_path):
        if any(part in root for part in (os.sep + "node_modules", os.sep + ".venv",
                                         os.sep + ".git", os.sep + "__pycache__")):
            continue
        for name in files:
            if not name.endswith((".py", ".sql")):
                continue
            if scanned >= max_files:
                return out
            scanned += 1
            try:
                with open(os.path.join(root, name), "r", encoding="utf-8", errors="replace") as fh:
                    text = fh.read()
            except OSError:
                continue
            for m in _CREATE_TABLE_RE.finditer(text):
                table = m.group(1)
                if table in seen:
                    continue
                seen.add(table)
                out.append({"table": table, "ddl": m.group(0).strip()})
    return out


def gather_seed_context(
    workspace_path: str, *, excerpt_chars: int = 6000,
) -> SeedContext:
    """Assemble the workspace-level :class:`SeedContext` (schema + all stories' ACs)."""
    from harness import story_state  # lazy

    stories: list[dict[str, Any]] = []
    flow_kind = ""
    try:
        from harness.test_data_gen import detect_flow_kind
        flow_kind = detect_flow_kind(workspace_path)
        app = story_state.app_name_for_workspace(workspace_path)
        conn = story_state.open_story_db(workspace_path=workspace_path)
        try:
            for s in story_state.list_stories(conn, app):
                acs = story_state.list_acceptance_criteria(conn, app, s["id"])
                stories.append({
                    "story_key": s.get("story_key"),
                    "title": s.get("title"),
                    "acceptance_criteria": [
                        {"ac_key": a.get("ac_key"), "text": a.get("text", "")}
                        for a in acs if a.get("ac_key")
                    ],
                })
        finally:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass
    except Exception as exc:  # noqa: BLE001
        logger.warning("[acceptance_gen] seed context story gather failed: %s", exc)

    return SeedContext(
        flow_kind=flow_kind,
        table_schemas=discover_table_schemas(workspace_path),
        data_model_excerpt=_read_excerpt(workspace_path, "docs/SPEC_DATA_MODEL.md", max_chars=excerpt_chars),
        stories=stories,
    )


__all__ = [
    "CHECK_NOT_RUNTIME",
    "StoryAcceptanceContext", "AcceptanceScenario", "AcceptanceGenResult",
    "generate_acceptance_scenarios", "fallback_acceptance_scenarios",
    "validate_scenarios", "build_user_prompt", "build_system_prompt",
    "render_integration_file", "integration_function_name",
    "discover_routes", "discover_response_models",
    "gather_story_acceptance_context",
    "discover_app_factory", "render_acceptance_conftest", "discover_db_env_var",
    "discover_db_override", "DbOverride", "DB_VALUE_PATH", "DB_VALUE_URL",
    "AuthContract", "ACCEPTANCE_CREDENTIAL", "discover_auth_contract",
    "AuthScheme", "auth_schemes_in", "find_auth_schemes",
    "auth_contract_from_conftest",
    "GENERATED_CONFTEST_MARKER",
    # Seed generator
    "SeedContext", "SeedGenResult", "generate_seed_data_llm", "validate_seed",
    "build_seed_prompt", "discover_table_schemas", "gather_seed_context",
]
