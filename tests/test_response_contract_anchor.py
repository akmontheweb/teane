"""Acceptance scenarios must assert the response keys the API really returns.

``gather_story_acceptance_context`` gave the generator ``METHOD /path`` and
prose — never the response body's shape. So it invented envelope keys from the
criterion wording while ``test_generation`` read the real schema source, and
the two independently-invented shapes could not both be satisfied.

lumina 969f8e1c: ``tests/acceptance/test_story_001_acceptance.py`` asserted
``body['items']``; ``server/tests/test_main.py`` asserted ``"birthdays" in
body``. Renaming the response key to satisfy one broke the other, the
diagnostics oscillated, and the run died on its distraction budget.

Discovery then had to stop filtering by class NAME. lumina-run11-20260923-0040
returned to the same failure with the anchor in place: ``GET /api/birthdays``
declares ``response_model=BirthdayPage`` and that name matches no suffix in
``_RESPONSE_NAME_RE``, so the envelope was dropped, the generator saw only the
ITEM shape and asserted ``body[0]['first_name']`` against
``{"birthdays": [...], "total": ...}``. All 10 acceptance criteria failed and
were reported as production defects.
"""

from __future__ import annotations

from harness.acceptance_gen import (
    StoryAcceptanceContext,
    build_user_prompt,
    discover_response_models,
    discover_route_response_literals,
)


def _write(tmp_path, rel, body):
    p = tmp_path / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(body, encoding="utf-8")


class TestDiscovery:
    def test_finds_response_models_and_their_fields(self, tmp_path):
        _write(tmp_path, "app/schemas.py", (
            "from pydantic import BaseModel\n"
            "class BirthdayResponse(BaseModel):\n"
            "    id: int\n"
            "    first_name: str\n"
            "class BirthdayListResponse(BaseModel):\n"
            "    items: list[BirthdayResponse]\n"
        ))
        got = discover_response_models(str(tmp_path))
        assert got["BirthdayResponse"] == ["id", "first_name"]
        assert got["BirthdayListResponse"] == ["items"]

    def test_resolves_inherited_fields(self, tmp_path):
        # The real shape of `UpcomingBirthdayResponse(BirthdayResponse)`:
        # one declared field, four inherited.
        _write(tmp_path, "app/schemas.py", (
            "from pydantic import BaseModel\n"
            "class BirthdayResponse(BaseModel):\n"
            "    id: int\n"
            "    first_name: str\n"
            "class UpcomingBirthdayResponse(BirthdayResponse):\n"
            "    days_left: int\n"
        ))
        got = discover_response_models(str(tmp_path))
        assert got["UpcomingBirthdayResponse"] == ["id", "first_name", "days_left"]

    def test_module_level_code_is_not_mistaken_for_fields(self, tmp_path):
        # A regex slice running to the next class swept up trailing module
        # code and reported `try` as a response field.
        _write(tmp_path, "app/schemas.py", (
            "from pydantic import BaseModel\n"
            "class ThingResponse(BaseModel):\n"
            "    name: str\n"
            "\n"
            "def validate(value: str) -> str:\n"
            "    try:\n"
            "        return value\n"
            "    except ValueError:\n"
            "        raise\n"
        ))
        assert discover_response_models(str(tmp_path))["ThingResponse"] == ["name"]

    def test_non_response_models_are_excluded(self, tmp_path):
        _write(tmp_path, "app/schemas.py", (
            "from pydantic import BaseModel\n"
            "class BirthdayCreate(BaseModel):\n"
            "    first_name: str\n"
            "class BirthdayResponse(BaseModel):\n"
            "    id: int\n"
        ))
        got = discover_response_models(str(tmp_path))
        assert "BirthdayResponse" in got and "BirthdayCreate" not in got

    def test_test_dirs_and_unparseable_files_are_skipped(self, tmp_path):
        _write(tmp_path, "tests/schemas.py", (
            "from pydantic import BaseModel\n"
            "class LeakedResponse(BaseModel):\n    x: int\n"
        ))
        _write(tmp_path, "app/broken.py", "from pydantic import BaseModel\nclass (:\n")
        assert discover_response_models(str(tmp_path)) == {}

    def test_model_config_is_not_a_field(self, tmp_path):
        _write(tmp_path, "app/schemas.py", (
            "from pydantic import BaseModel, ConfigDict\n"
            "class ThingResponse(BaseModel):\n"
            "    model_config: ConfigDict = ConfigDict()\n"
            "    name: str\n"
        ))
        assert discover_response_models(str(tmp_path))["ThingResponse"] == ["name"]


class TestPromptCarriesTheContract:
    @staticmethod
    def _ctx(**over):
        base = dict(
            story_key="STORY-001", title="Directory", description="",
            acceptance_criteria=[{"ac_key": "STORY-001.AC-1", "text": "List all"}],
            routes=[{"method": "GET", "path": "/api/birthdays"}],
        )
        base.update(over)
        return StoryAcceptanceContext(**base)

    def test_real_keys_reach_the_prompt(self):
        p = build_user_prompt(
            self._ctx(response_models={"BirthdayListResponse": ["items"]}),
            max_scenarios=5,
        )
        assert "Response schemas (read from the code" in p
        assert "BirthdayListResponse: items" in p

    def test_prompt_forbids_inventing_an_envelope_key(self):
        p = build_user_prompt(
            self._ctx(response_models={"BirthdayListResponse": ["items"]}),
            max_scenarios=5,
        )
        assert "Do NOT invent a different envelope key" in p
        assert "contradict" in p

    def test_section_absent_when_nothing_discovered(self):
        p = build_user_prompt(self._ctx(), max_scenarios=5)
        assert "Response schemas" not in p


class TestRouteDeclaredModelsAreAlwaysIncluded:
    """What a route DECLARES beats what a class is called. The name pattern
    is the fallback for apps that declare nothing, not the test."""

    def test_the_run11_envelope_is_discovered(self, tmp_path):
        _write(tmp_path, "app/schemas.py", (
            "from pydantic import BaseModel\n"
            "class BirthdayResponse(BaseModel):\n"
            "    id: int\n"
            "    first_name: str\n"
            "class BirthdayPage(BaseModel):\n"
            "    birthdays: list[BirthdayResponse]\n"
            "    total: int\n"
            "    limit: int\n"
            "    offset: int\n"
        ))
        _write(tmp_path, "app/api/birthdays.py", (
            "from fastapi import APIRouter\n"
            "from app.schemas import BirthdayPage, BirthdayResponse\n"
            "router = APIRouter()\n"
            "@router.get('', response_model=BirthdayPage)\n"
            "def list_birthdays():\n"
            "    ...\n"
        ))
        got = discover_response_models(str(tmp_path))
        assert got["BirthdayPage"] == ["birthdays", "total", "limit", "offset"], (
            "the envelope the endpoint declares must reach the generator"
        )
        assert got["BirthdayResponse"] == ["id", "first_name"]

    def test_a_dotted_declaration_is_resolved(self, tmp_path):
        _write(tmp_path, "app/schemas.py", (
            "from pydantic import BaseModel\n"
            "class Page(BaseModel):\n    rows: list[str]\n"
        ))
        _write(tmp_path, "app/api.py", (
            "from fastapi import APIRouter\n"
            "from app import schemas\n"
            "router = APIRouter()\n"
            "@router.get('/x', response_model=schemas.Page)\n"
            "def x():\n    ...\n"
        ))
        assert discover_response_models(str(tmp_path))["Page"] == ["rows"]

    def test_a_container_declaration_is_unwrapped(self, tmp_path):
        _write(tmp_path, "app/schemas.py", (
            "from pydantic import BaseModel\n"
            "class Row(BaseModel):\n    name: str\n"
        ))
        _write(tmp_path, "app/api.py", (
            "from fastapi import APIRouter\n"
            "from app.schemas import Row\n"
            "router = APIRouter()\n"
            "@router.get('/x', response_model=list[Row])\n"
            "def x():\n    ...\n"
        ))
        assert discover_response_models(str(tmp_path))["Row"] == ["name"]

    def test_response_model_dict_declares_no_shape(self, tmp_path):
        # `response_model=dict` is a real pattern in the wild and names no
        # model; it must not invent one.
        _write(tmp_path, "app/schemas.py", (
            "from pydantic import BaseModel\n"
            "class Internal(BaseModel):\n    x: int\n"
        ))
        _write(tmp_path, "app/api.py", (
            "from fastapi import APIRouter\n"
            "router = APIRouter()\n"
            "@router.get('/x', response_model=dict)\n"
            "def x():\n    ...\n"
        ))
        assert discover_response_models(str(tmp_path)) == {}

    def test_undeclared_request_models_are_still_excluded(self, tmp_path):
        # The name filter still earns its keep: nothing declares these.
        _write(tmp_path, "app/schemas.py", (
            "from pydantic import BaseModel\n"
            "class BirthdayCreate(BaseModel):\n    first_name: str\n"
            "class ThingResponse(BaseModel):\n    id: int\n"
        ))
        got = discover_response_models(str(tmp_path))
        assert "ThingResponse" in got and "BirthdayCreate" not in got


class TestEndpointsThatDeclareNoShape:
    """``response_model=dict`` declares nothing, so there is no class to read
    — but the handler usually spells the envelope out in its return.

    lumina-run15-20260924-1423: `GET /api/birthdays/upcoming` declares
    ``dict`` and returns ``{"birthdays": [...]}``. With no shape for it the
    generator guessed a bare list and wrote
    ``[item['first_name'] for item in data]``, which iterates a dict's KEYS.
    Eight of ten acceptance criteria failed on it — while the sibling
    endpoint, which declares ``response_model=BirthdayPage``, passed.
    """

    ROUTER = (
        "from fastapi import APIRouter\n"
        "router = APIRouter(prefix='/api/birthdays')\n"
        "@router.get('/upcoming', response_model=dict)\n"
        "def get_upcoming():\n"
        "    return {'birthdays': [u.model_dump() for u in upcoming]}\n"
    )

    def test_the_run15_envelope_is_discovered(self, tmp_path):
        _write(tmp_path, "app/api.py", self.ROUTER)
        got = discover_route_response_literals(str(tmp_path))
        assert got == {"GET /api/birthdays/upcoming (returned body)": ["birthdays"]}

    def test_an_async_handler_counts(self, tmp_path):
        _write(tmp_path, "app/api.py", (
            "from fastapi import APIRouter\n"
            "router = APIRouter()\n"
            "@router.get('/x')\n"
            "async def x():\n"
            "    return {'items': [], 'total': 0}\n"
        ))
        got = discover_route_response_literals(str(tmp_path))
        assert got["GET /x (returned body)"] == ["items", "total"]

    def test_a_declared_model_is_left_to_the_schema_reader(self, tmp_path):
        # The declared model is the authority; reading the handler too could
        # contradict it.
        _write(tmp_path, "app/api.py", (
            "from fastapi import APIRouter\n"
            "router = APIRouter()\n"
            "@router.get('/x', response_model=BirthdayPage)\n"
            "def x():\n"
            "    return {'whatever': 1}\n"
        ))
        assert discover_route_response_literals(str(tmp_path)) == {}

    def test_a_handler_returning_a_model_instance_yields_nothing(self, tmp_path):
        _write(tmp_path, "app/api.py", (
            "from fastapi import APIRouter\n"
            "router = APIRouter()\n"
            "@router.get('/x')\n"
            "def x():\n"
            "    return BirthdayPage(birthdays=[], total=0)\n"
        ))
        assert discover_route_response_literals(str(tmp_path)) == {}

    def test_non_route_functions_are_ignored(self, tmp_path):
        _write(tmp_path, "app/util.py", (
            "def helper():\n"
            "    return {'not': 'a response'}\n"
        ))
        assert discover_route_response_literals(str(tmp_path)) == {}

    def test_tests_and_broken_files_are_skipped(self, tmp_path):
        _write(tmp_path, "tests/api.py", self.ROUTER)
        _write(tmp_path, "app/broken.py", "@router.get('/x')\ndef (:\n")
        assert discover_route_response_literals(str(tmp_path)) == {}

    def test_both_sources_reach_the_context(self, tmp_path):
        # The merge must not let a literal shadow a declared model, nor drop
        # the endpoints only a literal describes.
        _write(tmp_path, "app/schemas.py", (
            "from pydantic import BaseModel\n"
            "class BirthdayPage(BaseModel):\n"
            "    birthdays: list\n    total: int\n"
        ))
        _write(tmp_path, "app/api.py", self.ROUTER + (
            "@router.get('', response_model=BirthdayPage)\n"
            "def listing():\n"
            "    return page\n"
        ))
        merged = {
            **discover_route_response_literals(str(tmp_path)),
            **discover_response_models(str(tmp_path)),
        }
        assert merged["BirthdayPage"] == ["birthdays", "total"]
        assert merged["GET /api/birthdays/upcoming (returned body)"] == ["birthdays"]

    def test_the_prompt_shows_the_endpoint_shape(self, tmp_path):
        ctx = StoryAcceptanceContext(
            story_key="STORY-001", title="t", description="d",
            acceptance_criteria=[{"ac_key": "AC-1", "text": "shows names"}],
            routes=[{"method": "GET", "path": "/api/birthdays/upcoming"}],
            response_models={
                "GET /api/birthdays/upcoming (returned body)": ["birthdays"]},
            data_model_excerpt="", architecture_excerpt="", stack={},
        )
        prompt = build_user_prompt(ctx, max_scenarios=5)
        assert "GET /api/birthdays/upcoming (returned body): birthdays" in prompt


class TestCrossCuttingRulesReachTheGenerator:
    """lumina-run17-20260924-2351. The generator verified a leap-day criterion
    through `GET /api/birthdays/upcoming`, an endpoint with a 30-DAY window.
    A February birthday is correctly absent in September, `next(...)` raised
    StopIteration, and repair spent the run chasing a defect that did not
    exist. The rule — "Only birthdays with days_left from 0 through 30
    inclusive are shown" — is IN the spec and was not in the prompt.
    """

    SPEC = (
        "# Software Requirements Specification\n\n"
        "## API conventions\n\n"
        "Collections come back wrapped in an envelope.\n\n"
        "## Time and date semantics\n\n"
        "- `days_left` runs from 0 through 30 inclusive.\n\n"
        "#### Story: STORY-001 - Dashboard\n\n"
        "**Acceptance Criteria:**\n\n- Alice is listed first.\n"
    )

    def test_the_head_is_read_and_the_stories_are_not(self, tmp_path):
        from harness.acceptance_gen import _cross_cutting_rules
        _write(tmp_path, "docs/SPEC_REQUIREMENTS.md", self.SPEC)
        rules = _cross_cutting_rules(str(tmp_path))
        assert "days_left` runs from 0 through 30" in rules
        assert "Collections come back wrapped" in rules
        assert "STORY-001" not in rules, "story bodies belong to the story slice"

    def test_a_missing_spec_is_not_fatal(self, tmp_path):
        from harness.acceptance_gen import _cross_cutting_rules
        assert _cross_cutting_rules(str(tmp_path)) == ""

    def test_trimming_stops_at_a_section_boundary(self, tmp_path):
        # A mid-section cut silently drops the tail of a rule the generator
        # is being told to obey.
        from harness.acceptance_gen import _cross_cutting_rules
        _write(tmp_path, "docs/SPEC_REQUIREMENTS.md", self.SPEC)
        rules = _cross_cutting_rules(str(tmp_path), max_chars=80)
        assert rules.endswith("\n") or rules.strip()
        assert "## Time and date semantics" not in rules or "0 through 30" in rules

    def test_the_prompt_presents_them_as_binding(self, tmp_path):
        ctx = StoryAcceptanceContext(
            story_key="STORY-001", title="t", description="d",
            acceptance_criteria=[{"ac_key": "AC-1", "text": "leap day"}],
            routes=[], response_models={},
            cross_cutting_rules="- `days_left` runs from 0 through 30 inclusive.",
            data_model_excerpt="", architecture_excerpt="", stack={},
        )
        prompt = build_user_prompt(ctx, max_scenarios=5)
        assert "0 through 30 inclusive" in prompt
        assert "cannot pass" in prompt


class TestClockFreeze:
    """A criterion about dates is otherwise unverifiable except by accident of
    the calendar."""

    def _ws(self, tmp_path):
        _write(tmp_path, "app/services/clock.py", (
            "from datetime import date, datetime, timezone\n"
            "class Clock:\n"
            "    @staticmethod\n"
            "    def today_utc() -> date:\n"
            "        return datetime.now(timezone.utc).date()\n"
            "    @staticmethod\n"
            "    def now_utc() -> datetime:\n"
            "        return datetime.now(timezone.utc)\n"
        ))
        _write(tmp_path, "app/deps.py", (
            "from app.services.clock import Clock\n"
            "def get_clock() -> Clock:\n"
            "    return Clock()\n"
        ))
        return str(tmp_path)

    def test_discovers_the_dependency_and_its_accessors(self, tmp_path):
        from harness.acceptance_gen import discover_clock_override
        got = discover_clock_override(self._ws(tmp_path))
        assert got["symbol"] == "get_clock" and got["module"] == "app.deps"
        assert got["date_methods"] == ["today_utc"]
        assert got["datetime_methods"] == ["now_utc"]

    def test_no_clock_is_not_an_error(self, tmp_path):
        from harness.acceptance_gen import discover_clock_override
        _write(tmp_path, "app/main.py", "app = 1\n")
        assert discover_clock_override(str(tmp_path)) is None

    def test_the_conftest_exposes_freeze_today(self, tmp_path):
        import ast
        from harness.acceptance_gen import (
            discover_clock_override, render_acceptance_conftest)
        src = render_acceptance_conftest(
            {"module": "app.main", "symbol": "create_app", "kind": "factory"},
            clock=discover_clock_override(self._ws(tmp_path)))
        ast.parse(src)
        assert "def freeze_today(self, d, tz=None):" in src
        # The dependency is resolved at CALL time, not bound at import: the
        # client fixture re-imports the app, and dependency_overrides keys on
        # identity. See TestTheFreezeSurvivesModulePurging.
        assert "_CLOCK_MODULE = 'app.deps'" in src
        assert "_CLOCK_SYMBOL = 'get_clock'" in src
        assert "dependency_overrides[_dep]" in src
        # every discovered accessor is overridden, or the app reads real time
        assert "def today_utc(self, *args, **kwargs):" in src
        assert "def now_utc(self, *args, **kwargs):" in src

    def test_no_clock_renders_no_freeze(self, tmp_path):
        import ast
        from harness.acceptance_gen import render_acceptance_conftest
        src = render_acceptance_conftest(
            {"module": "app.main", "symbol": "app", "kind": "singleton"},
            clock=None)
        ast.parse(src)
        assert "freeze_today" not in src and "_CLOCK_DEP" not in src

    def test_the_prompt_matches_what_the_conftest_provides(self):
        from harness.acceptance_gen import build_system_prompt
        with_clock = build_system_prompt(db_isolated=True, clock_available=True)
        without = build_system_prompt(db_isolated=True, clock_available=False)
        assert "client.freeze_today(" in with_clock
        assert "client.freeze_now(" in with_clock
        assert "freeze_today" not in without
        assert "no injectable clock" in without
        # The slot must never leak into a prompt either way.
        assert "{clock_rule}" not in with_clock and "{clock_rule}" not in without


class TestTheRun18Regressions:
    """lumina-run18-20260925-0748 lost its clock mid-run and the conftest
    withdrew `freeze_today` from tests already written against it."""

    def test_a_callable_provider_is_discovered(self, tmp_path):
        # Repair refactored `def get_clock() -> Clock` into a callable
        # instance so the dependency key would survive the conftest's module
        # purging — a correct change that discovery must not lose.
        from harness.acceptance_gen import discover_clock_override
        _write(tmp_path, "app/services/clock.py", (
            "from datetime import date, datetime\n"
            "class Clock:\n"
            "    @staticmethod\n"
            "    def today_utc() -> date: ...\n"
            "    @staticmethod\n"
            "    def now_utc() -> datetime: ...\n"
        ))
        _write(tmp_path, "app/deps.py", (
            "import sys\n"
            "from app.services.clock import Clock\n"
            "class _ClockProvider:\n"
            "    def __call__(self) -> Clock:\n"
            "        return Clock()\n"
            "get_clock: _ClockProvider = _ClockProvider()\n"
        ))
        got = discover_clock_override(str(tmp_path))
        assert got is not None, "a callable provider is still a clock seam"
        assert got["symbol"] == "get_clock"
        assert got["date_methods"] == ["today_utc"], (
            "the provider is not the clock — __call__'s return type is"
        )

    def test_an_unannotated_assignment_is_discovered(self, tmp_path):
        from harness.acceptance_gen import discover_clock_override
        _write(tmp_path, "app/clock.py", (
            "from datetime import date\n"
            "class Clock:\n"
            "    @staticmethod\n"
            "    def today() -> date: ...\n"
            "class Provider:\n"
            "    def __call__(self) -> Clock: ...\n"
        ))
        _write(tmp_path, "app/deps.py",
               "from app.clock import Provider\nget_clock = Provider()\n")
        got = discover_clock_override(str(tmp_path))
        assert got and got["date_methods"] == ["today"]

    def test_a_non_clock_assignment_is_ignored(self, tmp_path):
        from harness.acceptance_gen import discover_clock_override
        _write(tmp_path, "app/deps.py",
               "class Thing:\n    def __call__(self): ...\nget_thing = Thing()\n")
        assert discover_clock_override(str(tmp_path)) is None


class TestTheConftestNeverWithdrawsAFixture:
    """The conftest is re-rendered every acceptance pass; the per-story test
    files persist. A pass that loses the clock must not delete `freeze_today`
    from under tests that already call it."""

    def _dirs(self, tmp_path, *, test_uses_freeze: bool, symbol_present: bool):
        from harness import acceptance_node as an
        ws = tmp_path
        (ws / "tests" / "acceptance").mkdir(parents=True)
        body = ("def test_x(client):\n    client.freeze_today(1)\n"
                if test_uses_freeze else "def test_x(client):\n    pass\n")
        (ws / "tests" / "acceptance" / "test_story_001_acceptance.py").write_text(body)
        (ws / "app").mkdir()
        (ws / "app" / "deps.py").write_text(
            "get_clock = 1\n" if symbol_present else "nothing = 1\n")
        state = {"node_state": {"acceptance_clock_override": {
            "module": "app.deps", "symbol": "get_clock",
            "date_methods": ["today_utc"], "datetime_methods": []}}}
        return an, state, str(ws)

    def test_reused_when_tests_still_call_it(self, tmp_path):
        an, state, ws = self._dirs(tmp_path, test_uses_freeze=True,
                                   symbol_present=True)
        got = an._remembered_clock(state, ws, "tests/acceptance")
        assert got and got["symbol"] == "get_clock"

    def test_not_reused_when_no_test_needs_it(self, tmp_path):
        an, state, ws = self._dirs(tmp_path, test_uses_freeze=False,
                                   symbol_present=True)
        assert an._remembered_clock(state, ws, "tests/acceptance") is None

    def test_not_reused_when_the_symbol_is_gone(self, tmp_path):
        # Rendering an import for a deleted symbol turns every acceptance
        # test into a collection error — worse than the failure it guards.
        an, state, ws = self._dirs(tmp_path, test_uses_freeze=True,
                                   symbol_present=False)
        assert an._remembered_clock(state, ws, "tests/acceptance") is None

    def test_nothing_remembered_is_not_an_error(self, tmp_path):
        from harness import acceptance_node as an
        assert an._remembered_clock({}, str(tmp_path), "tests/acceptance") is None


class TestTheFreezeSurvivesModulePurging:
    """The client fixture purges every app module and re-imports the
    application for database isolation. FastAPI keys dependency_overrides by
    function IDENTITY, so a symbol bound at conftest-import time is a
    different object from the one the rebuilt app depends on and the
    override silently matches nothing.

    lumina runs 17, 21 and 22 all reported "the endpoint returns an empty
    birthdays list instead of the seeded birthdays": freeze_today appeared
    to succeed, the app kept the real clock, and records seeded around the
    frozen date fell outside the live 30-day window. Run 18's model
    diagnosed it from the production side, pinning get_clock in sys.modules
    "so its identity survives module purging by test fixtures" — a
    workaround for a harness defect the application should not have to
    carry.
    """

    APP = (
        "from datetime import date, datetime, timezone\n"
        "class Clock:\n"
        "    @staticmethod\n"
        "    def today_utc() -> date: ...\n"
        "    @staticmethod\n"
        "    def now_utc() -> datetime: ...\n"
        "def get_clock() -> Clock:\n"
        "    return Clock()\n"
    )

    def _clock_ns(self, tmp_path):
        """Exec the rendered clock plumbing alone (no FastAPI needed)."""
        from harness.acceptance_gen import (
            discover_clock_override, render_acceptance_conftest)
        _write(tmp_path, "app/__init__.py", "")
        _write(tmp_path, "app/deps.py", self.APP)
        src = render_acceptance_conftest(
            {"module": "app.main", "symbol": "create_app", "kind": "factory"},
            db_env_var="DATABASE_PATH",
            clock=discover_clock_override(str(tmp_path)))
        start = src.index("import importlib as _importlib")
        end = src.index("_ACCEPTANCE_BASE_URL")
        ns: dict = {}
        exec(src[start:end], ns)
        return ns, src

    def test_resolution_follows_the_reimported_app(self, tmp_path, monkeypatch):
        import importlib
        import sys
        ns, _ = self._clock_ns(tmp_path)
        monkeypatch.syspath_prepend(str(tmp_path))

        first = importlib.import_module("app.deps").get_clock
        for m in [m for m in list(sys.modules)
                  if m == "app" or m.startswith("app.")]:
            sys.modules.pop(m, None)
        second = importlib.import_module("app.deps").get_clock

        assert first is not second, "precondition: the purge rebinds the symbol"
        assert ns["_clock_dependency"]() is second, (
            "the override must key on the object the LIVE app depends on"
        )

    def test_the_dependency_is_not_bound_at_import(self, tmp_path):
        # The regression itself: a module-level `from ... import get_clock`
        # freezes the identity before the fixture ever rebuilds the app.
        _, src = self._clock_ns(tmp_path)
        assert "import get_clock as _CLOCK_DEP" not in src
        assert "_clock_dependency()" in src

    def test_a_freeze_that_matches_nothing_fails_loudly(self, tmp_path):
        # Silence is what cost three runs: the test read as pinned while the
        # app kept real time.
        _, src = self._clock_ns(tmp_path)
        assert "could not install its clock override" in src
        assert "no longer exists" in src


class TestCriteriaReachConsumersAsWritten:
    """A criterion is its Given/When/Then, not its title.

    The DB stores "Upcoming birthdays are shown sorted by next occurrence".
    The specification states the clock to assume (2026-01-15), the rows to
    seed (Alice 1990-01-16, Bob 1985-02-10, Carol 1992-03-20), the expected
    values (days_left 1 and 26), the ordering (Alice before Bob) and the
    exclusion (Carol absent). Every consumer received the first and none
    received the second, so each invented its own data and expectations —
    the envelope guesses, the out-of-window dates and the impossible
    orderings of lumina runs 11-22.
    """

    SPEC = (
        "# Software Requirements Specification\n\n"
        "## API conventions\n\nEnvelope everything.\n\n"
        "#### Story: STORY-001 - Display upcoming birthdays\n\n"
        "**Parent feature:** FEAT-001\n\n"
        "**As a** employee\n**I want** a dashboard\n**So that** I know\n\n"
        "**Acceptance Criteria:**\n\n"
        "**Scenario: Upcoming birthdays are shown sorted by next occurrence**\n"
        "- Given the application clock is set to 2026-01-15T00:00:00Z\n"
        "- And Alice has date_of_birth 1990-01-16\n"
        "- Then Alice appears with days_left 1\n"
    )

    def _seeded(self, tmp_path):
        from harness import story_state as sst
        ws = tmp_path / "app"
        ws.mkdir(parents=True, exist_ok=True)
        app = sst.app_name_for_workspace(str(ws))
        conn = sst.open_story_db(workspace_path=str(ws))
        sst.create_requirements(conn, app, [
            {"req_key": "STORY-001", "kind": "safe_story", "title": "Display",
             "body": self.SPEC.split("**Parent feature:**", 1)[1]},
        ])
        conn.commit()
        conn.close()
        return str(ws)

    def test_the_given_when_then_is_extracted(self, tmp_path):
        from harness.acceptance_gen import _story_criteria_text
        got = _story_criteria_text(self._seeded(tmp_path), "STORY-001")
        assert "2026-01-15" in got and "days_left 1" in got
        # the As a / I want preamble is not a criterion
        assert "I want a dashboard" not in got

    def test_an_unknown_story_is_not_an_error(self, tmp_path):
        from harness.acceptance_gen import _story_criteria_text
        assert _story_criteria_text(self._seeded(tmp_path), "STORY-404") == ""

    def test_the_acceptance_prompt_carries_the_data_and_the_keys(self):
        from harness.acceptance_gen import StoryAcceptanceContext, build_user_prompt
        ctx = StoryAcceptanceContext(
            story_key="STORY-001", title="t", description="d",
            acceptance_criteria=[{"ac_key": "STORY-001.AC-1",
                                  "text": "shown sorted"}],
            criteria_as_specified=(
                "**Scenario: sorted**\n- Given the clock is 2026-01-15\n"
                "- Then Alice appears with days_left 1\n"),
            routes=[], response_models={}, data_model_excerpt="",
            architecture_excerpt="", stack={},
        )
        prompt = build_user_prompt(ctx, max_scenarios=5)
        assert "2026-01-15" in prompt and "days_left 1" in prompt
        assert "STORY-001.AC-1" in prompt, "the keys are still needed for verifies"
        assert "rather than inventing your own" in prompt

    def test_titles_alone_still_render_when_the_spec_is_absent(self):
        from harness.acceptance_gen import StoryAcceptanceContext, build_user_prompt
        ctx = StoryAcceptanceContext(
            story_key="STORY-001", title="t", description="d",
            acceptance_criteria=[{"ac_key": "AC-1", "text": "shown sorted"}],
            routes=[], response_models={}, data_model_excerpt="",
            architecture_excerpt="", stack={},
        )
        prompt = build_user_prompt(ctx, max_scenarios=5)
        assert "AC-1: shown sorted" in prompt
        assert "rather than inventing your own" not in prompt
