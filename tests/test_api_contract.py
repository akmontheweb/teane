"""The API contract block, and the requirements checked against it."""

from __future__ import annotations

import asyncio
import json

import pytest

from harness import acceptance_gen, api_contract, contract_check, graph

_ENDPOINTS = [
    {"method": "GET", "path": "/api/items/{id}", "path_params": {"id": "uuid"},
     "success": [{"status": 200, "body": {"id": "uuid"}}],
     "errors": [{"status": 404, "code": "NOT_FOUND"}],
     "example": {"request": "GET /api/items/x"}},
    {"method": "GET", "path": "/api/items",
     "query": {"sort": ["name_asc", "age"], "page": "integer"},
     "success": [{"status": 200, "body": {"items": []}}], "errors": [],
     "example": {"request": "GET /api/items"}},
    {"method": "POST", "path": "/api/items/import",
     "success": [{"status": 200, "body": {"errors": [{"code": "DUPLICATE_ID"}]}}],
     "errors": [{"status": 400, "code": "INVALID_FILE"}],
     "example": {"request": "POST /api/items/import"}},
]


def _architecture(endpoints=_ENDPOINTS, common=()):
    block = {"api_contract": {"endpoints": endpoints, "common_errors": list(common)}}
    return ("# Architecture\n\n## API Contract\n\n```json\n"
            + json.dumps(block, indent=2) + "\n```\n\n## Tests\n\nText.\n")


def _requirements(*steps, title="Case"):
    return (f"## Epic: EPIC-001\n\n#### Story: STORY-001 — Items\n\n"
            f"**Acceptance Criteria:**\n\n**Scenario: {title}**\n"
            + "".join(f"- {s}\n" for s in steps))


def test_criteria_that_fit_the_contract_are_silent():
    requirements = _requirements(
        "Given an item exists",
        "When the user sends `GET /api/items/5b0f0c52-8d1e-4d6a-9a53-1f2b7c9e4a10`",
        "Then the system returns HTTP 200")
    assert api_contract.mismatches(requirements, _architecture()) == []


@pytest.mark.parametrize("steps, said", [
    (("When the user sends `GET /api/items?sort=name_asc`",
      "Then the system returns HTTP 409"), "status 409"),
    (("When the user sends `GET /api/items?sort=name_asc`",
      "Then the system returns HTTP 200 with error code `TOO_MANY`"), "`TOO_MANY`"),
    (("When the user sends `GET /api/items?order=age`",
      "Then the system returns HTTP 200"), "query parameter `order`"),
    (("When the user sends `DELETE /api/items/{id}`",
      "Then the system returns HTTP 204"), "no such endpoint"),
])
def test_each_disagreement_is_named(steps, said):
    found = api_contract.mismatches(_requirements(*steps), _architecture())
    assert len(found) == 1 and said in found[0], found


@pytest.mark.parametrize("steps", [
    # The example is meant to be rejected.
    ("When the user sends `GET /api/items?page=abc`",
     "Then the system returns HTTP 400"),
    # A request that is meant to find no route.
    ("When the user sends `DELETE /api/items/{id}`",
     "Then the system returns HTTP 405"),
    # A code reported inside a successful body.
    ("When the user sends `POST /api/items/import`",
     "Then the system returns HTTP 200 with row error code `DUPLICATE_ID`"),
])
def test_what_is_not_a_disagreement(steps):
    architecture = _architecture(
        _ENDPOINTS[:1] + [dict(_ENDPOINTS[1], errors=[{"status": 400, "code": "X_Y"}]),
                          _ENDPOINTS[2]])
    assert api_contract.mismatches(_requirements(*steps), architecture) == []


def test_common_errors_belong_to_every_endpoint():
    requirements = _requirements(
        "When the user sends `GET /api/items`",
        "Then the system returns HTTP 401 with error code `NOT_SIGNED_IN`")
    assert api_contract.mismatches(requirements, _architecture())
    assert api_contract.mismatches(requirements, _architecture(
        common=[{"status": 401, "code": "NOT_SIGNED_IN"}])) == []


def test_a_static_path_is_not_taken_for_an_id():
    listed = [_ENDPOINTS[0], dict(_ENDPOINTS[0], path="/api/items/today", path_params={})]
    requirements = _requirements("When the user sends `GET /api/items/today`",
                                 "Then the system returns HTTP 200")
    assert api_contract.mismatches(requirements, _architecture(listed)) == []


@pytest.mark.parametrize("architecture, said", [
    ("# A\n\nNo block.\n", "no API contract block"),
    ('# A\n\n```json\n{"api_contract": {"endpoints": [,]}}\n```\n', "cannot be read"),
])
def test_a_missing_or_broken_block_is_a_difference(architecture, said):
    requirements = _requirements("When the user sends `GET /api/items`")
    (only,) = api_contract.mismatches(requirements, architecture)
    assert said in only


def test_an_app_with_no_api_needs_no_block():
    requirements = _requirements("When the user runs the command")
    assert api_contract.mismatches(requirements, "# A\n\nA command line tool.\n") == []


def test_the_report_comes_and_goes(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "SPEC_REQUIREMENTS.md").write_text(_requirements(
        "When the user sends `GET /api/items`", "Then the system returns HTTP 409"))
    (docs / "SPEC_ARCHITECTURE.md").write_text(_architecture())
    assert contract_check.write_report(str(tmp_path))
    assert "409" in (tmp_path / contract_check.REPORT_PATH).read_text()
    (docs / "SPEC_REQUIREMENTS.md").write_text(_requirements(
        "When the user sends `GET /api/items`", "Then the system returns HTTP 200"))
    assert contract_check.write_report(str(tmp_path)) == []
    assert not (tmp_path / contract_check.REPORT_PATH).exists()


def test_a_rewrite_that_loses_the_contract_is_refused():
    before = _architecture() + "x" * 50
    after = before.replace('"api_contract"', '"api_gone"')
    assert any("API contract" in loss
               for loss in graph._rewrite_losses(before, after, "ARCHITECTURE"))
    assert graph._rewrite_losses(before, before, "ARCHITECTURE") == []


def test_the_test_writer_gets_the_whole_contract_once(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    long = [dict(_ENDPOINTS[0], path=f"/api/things{n}/{{id}}") for n in range(60)]
    (docs / "SPEC_ARCHITECTURE.md").write_text(_architecture(long))
    block = api_contract.block_text((docs / "SPEC_ARCHITECTURE.md").read_text())
    ctx = acceptance_gen.StoryAcceptanceContext(
        story_key="STORY-001", title="Items", description="", acceptance_criteria=[],
        api_contract=block,
        architecture_excerpt=acceptance_gen.architecture_contract_excerpt(str(tmp_path)))
    prompt = acceptance_gen.build_user_prompt(ctx, max_scenarios=3)
    assert "/api/things59/{id}" in prompt
    assert prompt.count('"api_contract"') == 1


def test_the_architecture_writer_is_asked_for_the_block():
    from harness import cli

    prompt = cli._ARCHITECTURE_SYNTHESIS_PROMPT.format(
        requirements="R", inventory_instruction="I",
        contract_instruction=api_contract.INSTRUCTION)
    assert '"api_contract"' in prompt
    example = api_contract.find_block(prompt)[1]
    assert example and api_contract.endpoints(prompt)


def test_a_401_needs_the_login_seam():
    requirements = _requirements("When the user sends `GET /api/items`",
                                 "Then the system returns HTTP 401")
    common = [{"status": 401}]
    architecture = _architecture(common=common).replace(
        '"api_contract"', '"test_seams": {"auth": null}, "api_contract"')
    assert any("test_seams.auth" in g
               for g in api_contract.mismatches(requirements, architecture))
    assert api_contract.mismatches(requirements, architecture.replace(
        '"auth": null', '"auth": {"header": "X-API-Key"}')) == []


def test_the_seams_match_what_the_harness_discovers(tmp_path):
    # An app written exactly as the architect is told must be drivable.
    app = tmp_path / "server" / "app"
    app.mkdir(parents=True)
    (app / "clock.py").write_text(
        "from datetime import date, datetime, timezone\n\n"
        "def now() -> datetime:\n    return datetime.now(timezone.utc)\n\n"
        "def today() -> date:\n    return now().date()\n")
    (app / "config.py").write_text(
        "from pydantic_settings import BaseSettings, SettingsConfigDict\n\n"
        "class Settings(BaseSettings):\n"
        "    model_config = SettingsConfigDict(env_prefix=\"APP_\")\n"
        "    database_url: str = \"sqlite:///./app.db\"\n")
    assert acceptance_gen.discover_db_override(str(tmp_path)).env_var == "APP_DATABASE_URL"
    assert acceptance_gen.discover_clock_override(str(tmp_path))["symbol"] in ("now", "today")
    for name in ("server/app/clock.py", "server/app/config.py", "APP_DATABASE_URL"):
        assert name in api_contract.SEAMS_INSTRUCTION


# -- What an independent review found ------------------------------------------


@pytest.mark.parametrize("steps, said", [
    (("When the user sends `GET /api/items/missing-id`",
      "Then the system returns HTTP 404 with error code `NOT_FOUND`"), "`missing-id`"),
    (("When the user sends `GET /api/items?sort=alpha`",
      "Then the system returns HTTP 200"), "`sort=alpha`"),
])
def test_a_wrong_example_value_is_reported_and_never_sent_to_the_rewrite(steps, said):
    requirements = _requirements(*steps)
    assert api_contract.mismatches(requirements, _architecture()) == []
    (only,) = api_contract.misfits(requirements, _architecture())
    assert said in only


@pytest.mark.parametrize("steps", [
    ("When the user sends `GET /api/items`", "Then the system returns 120 contacts"),
    ("Given an item created with `POST /api/items/import`",
     "When the user sends `GET /api/items`", "Then the system returns HTTP 200"),
    ("When the user sends `POST /api/items/import`", "Then the system returns HTTP 200",
     "And opening the new item returns HTTP 409"),
    ("When the user sends `GET /api/items?page=abc`",
     "Then the request is rejected with a 400"),
    ("When the user sends `GET /api/items?page=N`", "Then the system returns HTTP 200"),
    ("When the browser loads `GET /`", "Then the page shows"),
    ("When the job calls `GET https://data.example.gov/submissions/1.json`",
     "Then the figures are stored"),
    ("When any `GET /api/*` request is made", "Then it is logged"),
])
def test_correct_text_raises_nothing(steps):
    endpoints = [_ENDPOINTS[0],
                 dict(_ENDPOINTS[1], errors=[{"status": 400, "code": "BAD_PAGE"}]),
                 _ENDPOINTS[2]]
    requirements = _requirements(*steps)
    assert api_contract.mismatches(requirements, _architecture(endpoints)) == []
    assert api_contract.misfits(requirements, _architecture(endpoints)) == []


def test_what_the_spec_rules_out_is_not_required():
    requirements = (_requirements("When the user sends `GET /api/items`",
                                  "Then the system returns HTTP 200")
                    + "\n## 7. Assumptions and dependencies\n\n"
                    "- No sign-in: there is no `POST /api/login`.\n")
    assert api_contract.mismatches(requirements, _architecture()) == []


@pytest.mark.parametrize("steps", [
    ("When the user sends **GET** /api/items", "Then the system returns a 409."),
    ("When the user sends `GET` `/api/items`", "Then the status code is 409"),
    ("When a GET request to `/api/items` is made", "Then a `409` response is sent"),
    ("Given items, when `GET /api/items` is sent, then it responds with a 409.",),
    ("1. When the user sends `GET /api/items`", "2. Then HTTP 409 is returned"),
])
def test_common_layouts_are_read(steps):
    found = api_contract.mismatches(_requirements(*steps), _architecture())
    assert len(found) == 1 and "409" in found[0], found


def test_a_code_is_matched_whole():
    endpoints = [dict(_ENDPOINTS[0], errors=[{"status": 404, "code": "ITEM_NOT_FOUND"}])]
    requirements = _requirements(
        "When the user sends `GET /api/items/{id}`",
        "Then the system returns HTTP 404 with error code `NOT_FOUND`")
    assert any("`NOT_FOUND`" in g for g in
               api_contract.mismatches(requirements, _architecture(endpoints)))


def test_a_404_case_does_not_hide_a_missing_endpoint():
    requirements = (
        _requirements("When the user sends `DELETE /api/items/{id}`",
                      "Then the system returns HTTP 204", title="Deleted")
        + "\n**Scenario: Gone**\n- When the user sends `DELETE /api/items/{id}`\n"
          "- Then the system returns HTTP 404\n")
    assert any("no such endpoint" in g for g in
               api_contract.mismatches(requirements, _architecture()))


def test_the_block_keeps_its_closing_fence():
    architecture = _architecture()
    assert api_contract.block_text(architecture).endswith("\n```")
    assert "```" not in api_contract.without_block(architecture)


_LUMINA_LIKE = "".join(
    f"\n**Scenario: Case {n}**\n- When the user sends `{m} {p}`\n"
    f"- Then the system returns HTTP {s}\n"
    for n, (m, p, s) in enumerate([
        ("GET", "/api/items", 200), ("GET", "/api/items/{id}", 200),
        ("GET", "/api/items/{id}", 404), ("POST", "/api/items/import", 200),
        ("POST", "/api/items/import", 400)]))


@pytest.mark.parametrize("before", [
    "# A\n\nNo block.\n",
    '# A\n\n```json\n{"api_contract": {"endpoints": [] // none yet\n}}\n```\n',
    None,
])
def test_a_rewrite_that_adds_the_block_or_endpoints_comes_closer(before):
    requirements = _requirements("Given items") + _LUMINA_LIKE
    thin = [{"method": "GET", "path": "/api/items", "success": [{"status": 200}],
             "example": {"request": "x"}}]
    before = before or _architecture(thin)
    assert contract_check.closes_gaps(requirements, before, _architecture())
    assert not contract_check.closes_gaps(requirements, _architecture(), before)
    assert not contract_check.closes_gaps(requirements, before, before)


def test_loosening_a_type_is_seen():
    loose = [dict(_ENDPOINTS[0], path_params={"id": "string"}),
             dict(_ENDPOINTS[1], query={"sort": "string", "page": "integer"})]
    found = api_contract.loosened(_architecture(), _architecture(loose))
    assert len(found) == 2 and "`id`" in found[0] and "`sort`" in found[1]
    wider = [dict(_ENDPOINTS[1], query={"sort": ["name_asc", "age", "x"], "page": "int"})]
    assert api_contract.loosened(_architecture(), _architecture(wider)) == []


def test_a_rewrite_that_drops_the_seams_is_refused():
    before = _architecture().replace(
        '"api_contract"', '"test_seams": {"auth": null}, "api_contract"') + "x" * 50
    after = before.replace('"test_seams": {"auth": null}, ', "")
    assert any("test_seams" in loss
               for loss in graph._rewrite_losses(before, after, "ARCHITECTURE"))


def test_the_contract_is_not_read_as_the_architecture_summary():
    from harness import arch_summary

    summary = '```json\n{"schema_version": 1}\n```\n'
    text = summary + _architecture()
    assert arch_summary._extract_last_jsonc_block(text) == '{"schema_version": 1}'


# -- A third review, of the fixes themselves -----------------------------------


@pytest.mark.parametrize("steps", [
    ("When the user sends `GET /api/items`", "Then the response is not HTTP 500",
     "And the system returns HTTP 200"),
    ("When the user sends `GET /api/items`", "Then no request returns HTTP 500"),
    ("When the user sends `DELETE /api/items/{id}`", "Then the item is removed",
     "And a following `GET /api/items/{id}` returns HTTP 410"),
    ("When the user sends `POST /api/items/import`",
     "Then it returns HTTP 200 and an audit entry `ITEM_CREATED` is written"),
    ("When the user sends `POST /api/items/import`", "Then it returns HTTP 200",
     "And a warning with error code `POLICY_INVALID` is logged"),
])
def test_what_is_not_expected_of_the_response(steps):
    delete = {"method": "DELETE", "path": "/api/items/{id}",
              "success": [{"status": 204}], "example": {"request": "x"}}
    architecture = _architecture(_ENDPOINTS + [delete])
    assert api_contract.mismatches(_requirements(*steps), architecture) == []


def _one(path="/api/items", **fields):
    return [{"method": "GET", "path": path, "success": [{"status": 200}],
             "example": {"request": "x"}, **fields}]


def test_renaming_a_parameter_is_not_loosening():
    before = _architecture(_one(query={"pageSize": "integer"}))
    after = _architecture(_one(query={"page_size": "integer"}))
    assert api_contract.loosened(before, after) == []
    assert api_contract.loosened(before, _architecture(_one(query={}))) != []
    both = _architecture(_one("/a/{x}/{y}", path_params={"x": "uuid", "y": "integer"}))
    renamed = _architecture(_one("/a/{x}/{z}", path_params={"x": "uuid", "z": "integer"}))
    assert api_contract.loosened(both, renamed) == []


def test_loosening_is_seen_when_the_path_moves_too():
    before = _architecture(_one("/items/{id}", path_params={"id": "uuid"}))
    after = _architecture(_one("/api/v1/items/{id}", path_params={"id": "string"}))
    assert api_contract.loosened(before, after) != []


def test_an_unreadable_block_still_cannot_lose_endpoints_or_seams():
    many = [dict(_one(f"/api/t{n}")[0]) for n in range(10)]
    block = _architecture(many).replace(
        '"api_contract"', '"test_seams": {"auth": null}, "api_contract"')
    broken = block.replace('"common_errors": []', '"common_errors": [] // none') + "x" * 4000
    assert not api_contract.readable(broken)
    thin = _architecture(many[:1]) + "x" * 4000
    losses = " ".join(graph._rewrite_losses(broken, thin, "ARCHITECTURE"))
    assert "1 endpoint(s) against 10" in losses and "test seam" in losses


def test_emptied_seams_are_a_loss():
    before = _architecture().replace(
        '"api_contract"',
        '"test_seams": {"database_env_var": "APP_DATABASE_URL"}, "api_contract"')
    emptied = before.replace('{"database_env_var": "APP_DATABASE_URL"}', "{}")
    assert api_contract.seams_lost(before, emptied) == ["test_seams"]
    nulled = before.replace('"APP_DATABASE_URL"}', "null}")
    assert api_contract.seams_lost(before, nulled) == ["database_env_var"]


def test_deleting_an_incomplete_endpoint_is_not_progress():
    requirements = _requirements("When the user sends `GET /api/items`",
                                 "Then the system returns HTTP 200")
    bare = {"method": "GET", "path": "/api/other", "success": [{"status": 200}]}
    before = _architecture(_one() + [bare])
    assert not contract_check.closes_gaps(requirements, before, _architecture(_one()))
    done = _architecture(_one() + [dict(bare, example={"request": "x"})])
    assert contract_check.closes_gaps(requirements, before, done)


# -- A fourth review ------------------------------------------------------------


@pytest.mark.parametrize("then, status", [
    ("Then without a name it returns HTTP 422", 422),
    ("Then without a token the API returns HTTP 401", 401),
    ("Then the item is not saved and returns HTTP 409", 409),
    ("Then the response is not HTTP 500", None),
    ("Then it does not return HTTP 500", None),
    ("Then no request returns HTTP 500", None),
    ("Then it completes without returning HTTP 500", None),
])
def test_which_status_a_negation_covers(then, status):
    assert api_contract._expected(then, set())[0] == status


@pytest.mark.parametrize("then, codes", [
    ("Then the event is rejected with HTTP 409 and code `EVENT_CLASH`", {"EVENT_CLASH"}),
    ("Then the user must log in: HTTP 401 with code `AUTH_REQUIRED`", {"AUTH_REQUIRED"}),
    ("Then the metric is refused with HTTP 400 and code `BAD_METRIC`", {"BAD_METRIC"}),
    ("Then it returns HTTP 400 with code `INVALID_DATE`, and this is logged",
     {"INVALID_DATE"}),
    ("Then it returns HTTP 201 and an audit entry `ITEM_CREATED` is written", set()),
    ("Then a warning with error code `POLICY_INVALID` is logged", set()),
])
def test_which_codes_the_response_carries(then, codes):
    assert api_contract._expected(then, set())[1] == codes


def test_completing_an_endpoint_while_moving_it_is_progress():
    requirements = _requirements("When the user sends `GET /api/items`",
                                 "Then the system returns HTTP 200")
    bare = {"method": "GET", "path": "/items/other", "success": [{"status": 200}]}
    before = _architecture(_one() + [bare])
    after = _architecture(_one() + _one("/api/items/other"))
    assert contract_check.closes_gaps(requirements, before, after)


def test_a_removed_endpoint_is_not_mistaken_for_one_that_ends_alike():
    before = _architecture(_one("/items", query={"limit": "integer"})
                           + _one("/users/{id}/items"))
    assert api_contract.loosened(before, _architecture(_one("/users/{id}/items"))) == []


def _workspace(tmp_path, architecture):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "SPEC_ARCHITECTURE.md").write_text(architecture)
    return str(tmp_path)


def test_a_change_run_retires_the_contract(tmp_path):
    ws = _workspace(tmp_path, _architecture())
    assert api_contract.block_in_workspace(ws)
    asyncio.run(_patch_once(ws))
    assert api_contract.block_in_workspace(ws) == ""


async def _patch_once(ws):
    try:
        await graph.patching_node({"flow": "patch", "workspace_path": ws})
    except Exception:  # noqa: BLE001 - no model here; only the start matters
        pass


def test_no_contract_is_asked_for_once_there_is_code(tmp_path):
    requirements = _requirements("When the user sends `GET /api/items`",
                                 "Then the system returns HTTP 200")
    bare = "# Architecture\n\nNo block here.\n"
    ws = _workspace(tmp_path, bare)
    assert any("contract block" in g for g in
               contract_check.contract_divergences(requirements, bare, ws))
    (tmp_path / "app.py").write_text("x = 1\n")
    assert contract_check.contract_divergences(requirements, bare, ws) == []
    assert not contract_check.closes_gaps(requirements, bare, _architecture(), ws)
    assert contract_check.write_report(ws) == []


# -- A review of those fixes -----------------------------------------------------


@pytest.mark.parametrize("then, status", [
    ("Then no HTTP 500 is returned\nAnd the response status is 200", 200),
    ("Then it must not be HTTP 500", None),
    ("Then there is no status 500", None),
    ("Then no 500 response is produced", None),
    ("Then it does not respond with a status of 500", None),
    ("Then a request with no token returns HTTP 401", 401),
    ("Then a user who is not logged in receives HTTP 401", 401),
    ("Then an item that does not exist returns HTTP 404", 404),
])
def test_more_negations(then, status):
    assert api_contract._expected(then, set())[0] == status


@pytest.mark.parametrize("then", [
    "Then the error code `A_B` is written to the log",
    "Then the log contains the error code `A_B`",
    "Then it is recorded in the audit log with code `X_Y`",
    "Then the system logs the error `A_B` and `C_D`",
])
def test_more_recorded_codes(then):
    assert api_contract._expected(then, set())[1] == set()


@pytest.mark.parametrize("path", ["/users/{user_id}/items/{id}", "/tracker/items/{id}"])
def test_loosening_is_seen_wherever_the_endpoint_moved(path):
    before = _architecture(_one("/items/{id}", path_params={"id": "uuid"}))
    after = _architecture(_one(path, path_params={"id": "string"}))
    assert api_contract.loosened(before, after) != []


def test_a_block_the_rewrite_adds_to_built_code_is_refused(tmp_path):
    requirements = _requirements("When the user sends `GET /api/items`",
                                 "Then it fails with code `ITEM_GONE`")
    bare = "# Architecture\n\nNo block here.\n"
    ws = _workspace(tmp_path, bare)
    (tmp_path / "app.py").write_text("x = 1\n")
    named = bare + "\n`ITEM_GONE`\n"
    assert contract_check.closes_gaps(requirements, bare, named, ws)
    assert not contract_check.closes_gaps(
        requirements, bare, _architecture() + "`ITEM_GONE`\n", ws)


def test_a_mockup_in_the_product_notes_is_not_code(tmp_path):
    ws = _workspace(tmp_path, "# Architecture\n")
    (tmp_path / "product_spec").mkdir()
    (tmp_path / "product_spec" / "mockup.jsx").write_text("export default 1\n")
    assert contract_check._contract_applies("# Architecture\n", ws)


def test_the_retired_mark_is_committed_and_rolled_back_with_the_change(tmp_path):
    from harness import cli

    ws = _workspace(tmp_path, _architecture())
    api_contract.supersede(ws)
    assert api_contract.SUPERSEDED in cli._git_paths([], ws)


# -- Two stories, one response (lumina 01a2682c) -----------------------------------

_UPCOMING_BODY = {"today": [{"id": "uuid"}], "groups": {"this_week": [{"id": "uuid"}]}}


def _upcoming(notes=None, body=None):
    endpoint = {"method": "GET", "path": "/api/v1/birthdays/upcoming",
                "success": [{"status": 200, "body": body or _UPCOMING_BODY}],
                "example": {"request": "x"}}
    if notes:
        endpoint["notes"] = notes
    return _architecture([endpoint])


def _stories(*bodies):
    text = "# SRS\n"
    for n, body in enumerate(bodies, 1):
        text += (f"\n### Story: STORY-00{n} — S{n}\n\n**Implementation Note:**\n\n"
                 "- **Contract:** `GET /api/v1/birthdays/upcoming?days=7` → "
                 f"`200 {body}`.\n- **Output:** items.\n")
    return text


def test_a_story_names_a_response_key_the_contract_lacks():
    requirements = _stories('{ "groups": { "this_week": [...] } }')
    assert api_contract.story_bodies(requirements) == [
        ("STORY-001", "GET", "/api/v1/birthdays/upcoming?days=7", ["groups"])]
    assert api_contract.unmet(requirements, _upcoming(notes="x")) == {}
    lacking = _upcoming(notes="x", body={"today": [{"id": "uuid"}]})
    assert list(api_contract.unmet(requirements, lacking)) == [
        ("body", "GET", "/api/v1/birthdays/upcoming", "groups")]


def test_several_lists_need_notes_saying_what_each_holds():
    requirements = _stories('{ "today": [ {...} ] }', '{ "groups": {...} }')
    gaps = api_contract.unmet(requirements, _upcoming())
    assert list(gaps) == [("notes", "GET /api/v1/birthdays/upcoming")]
    sentence = next(iter(gaps.values()))
    assert "STORY-001 gives it {today}" in sentence and "STORY-002 gives it {groups}" in sentence
    assert api_contract.unmet(requirements, _upcoming(notes="this_week includes today")) == {}
    # One list: nothing to say.
    one = api_contract.unmet(requirements, _upcoming(body={"items": [1], "total": 1}))
    assert not any(key[0] == "notes" for key in one)
    # An object of lists is one list; two lists side by side at the top are two.
    nested = api_contract.unmet(requirements, _upcoming(body={"groups": {"a": [1], "b": [2]}}))
    assert not any(key[0] == "notes" for key in nested)
    flat = api_contract.unmet(requirements, _upcoming(body={"created": [1], "skipped": [2]}))
    assert ("notes", "GET /api/v1/birthdays/upcoming") in flat


def test_a_body_quoted_in_backticks_after_the_status_is_read():
    assert api_contract._BODY_START_RE.search('returns 200 `{"a": 1}`')


def test_a_rewrite_that_adds_the_notes_closes_the_gap_and_deleting_does_not():
    requirements = _stories('{ "today": [] }', '{ "groups": {} }')
    before = _upcoming()
    assert contract_check.closes_gaps(requirements, before, _upcoming(notes="n"))
    other = _architecture(_one("/api/other"))
    assert not contract_check.closes_gaps(requirements, before, other)
