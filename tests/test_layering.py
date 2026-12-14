"""ADR-0019: the layers of a specification and what follows from them."""

from __future__ import annotations

import os

import pytest

from harness import layering as L


def _story(key, title, feature, *, layer=None, uses=None, contract=None, steps=None):
    lines = [f"#### Story: {key} — {title}", f"**Parent feature:** {feature}"]
    if layer:
        lines.append(f"**Layer:** {layer}")
    if uses is not None:
        lines.append("**Uses:** " + (", ".join(uses) if uses else "none"))
    lines += ["", "**As a** developer", "**I want** it", "**So that** it works", "",
              "**Acceptance Criteria:**", "", "```gherkin",
              "Scenario: It works", "  Given a thing"]
    lines.append(f"  When {steps or 'the person opens it'}")
    lines += ["  Then it holds", "```", ""]
    if contract:
        lines += ["**Implementation Note:**", f"- **Contract:** {contract}", ""]
    return "\n".join(lines)


def _doc(*, order=("f", "i", "e"), foundation_epic=True, uses=True, logging=True):
    parts = []
    if foundation_epic:
        parts += ["## Epic: EPIC-001 — Platform foundation", "**Layer:** foundation", "",
                  "### Feature: FEAT-001 — Persistence", "**Parent epic:** EPIC-001", "",
                  _story("STORY-001", "Persist records in a relational database", "FEAT-001"),
                  "### Feature: FEAT-002 — Observability", "**Parent epic:** EPIC-001", "",
                  _story("STORY-002", "Structured logging with a request id" if logging
                         else "Configuration loading", "FEAT-002")]
    blocks = {
        "i": ["### Feature: FEAT-003 — Records API", "**Parent epic:** EPIC-002",
              "**Layer:** interface", "",
              _story("STORY-003", "Create a record", "FEAT-003",
                     contract="`POST /api/v1/records → 201`",
                     steps="the client calls POST /api/v1/records"),
              _story("STORY-004", "Read a record", "FEAT-003",
                     contract="`GET /api/v1/records/{id} → 200`")],
        "e": ["### Feature: FEAT-004 — Records screen", "**Parent epic:** EPIC-002",
              "**Layer:** experience", "",
              _story("STORY-005", "Show the records", "FEAT-004",
                     uses=["STORY-003", "STORY-004"] if uses else None)],
    }
    parts += ["## Epic: EPIC-002 — Records tracker", "Outcome epic.", ""]
    for k in order:
        if k in blocks:
            parts += blocks[k]
    return "\n".join(parts)


def test_layers_are_read_from_the_foundation_epic_and_the_features():
    s = L.parse(_doc())
    assert {e.key: e.layer for e in s.epics} == {"EPIC-001": "foundation", "EPIC-002": None}
    assert {f.key: f.layer for f in s.features} == {
        "FEAT-001": "foundation", "FEAT-002": "foundation",
        "FEAT-003": "interface", "FEAT-004": "experience"}
    assert L.story_layers(_doc()) == {
        "STORY-001": "foundation", "STORY-002": "foundation",
        "STORY-003": "interface", "STORY-004": "interface", "STORY-005": "experience"}


def test_a_sound_document_has_no_findings_and_is_usable():
    assert L.divergences(_doc()) == []
    assert L.unusable(_doc()) == []


def test_a_document_with_no_layers_is_reported_and_unusable():
    text = "## Epic: EPIC-001 — X\n### Feature: FEAT-001 — Y\n" + _story(
        "STORY-001", "A", "FEAT-001").replace("**Parent feature:** FEAT-001\n", "**Parent feature:** FEAT-001\n")
    assert "declare no layers" in L.divergences(text)[0]
    assert L.unusable(text) == ["the requirements declare no layer at all"]
    assert L.dependencies(text) == {}


def test_a_feature_without_a_layer_is_unusable():
    text = _doc().replace("**Layer:** experience\n", "")
    assert any("FEAT-004 declares no layer" in d for d in L.divergences(text))
    assert "FEAT-004 has no layer" in L.unusable(text)


def test_features_out_of_layer_order_inside_an_epic_are_found_but_not_unusable():
    text = _doc(order=("e", "i"))
    assert any("FEAT-003 (interface) comes after FEAT-004" in d for d in L.divergences(text))
    assert L.unusable(text) == []


def test_the_foundation_epic_must_be_first_and_hold_only_foundation():
    text = _doc()
    swapped = text.replace("## Epic: EPIC-001 — Platform foundation", "## Epic: EPIC-009 — Platform foundation")
    assert not any("comes after" in d and "foundation epic" in d for d in L.divergences(swapped))
    after = "## Epic: EPIC-002 — Records tracker\n" + text.split("## Epic: EPIC-002 — Records tracker\n")[1] \
        + "\n" + text.split("## Epic: EPIC-002 — Records tracker\n")[0]
    assert any("foundation epic EPIC-001 comes after EPIC-002" in d for d in L.divergences(after))
    mixed = text.replace("### Feature: FEAT-002 — Observability\n**Parent epic:** EPIC-001",
                         "### Feature: FEAT-002 — Observability\n**Parent epic:** EPIC-001\n**Layer:** interface")
    assert any("FEAT-002 is interface but sits in the foundation epic" in d for d in L.divergences(mixed))


def test_an_experience_story_that_owns_an_endpoint_or_asserts_http_is_found():
    text = _doc().replace(
        "#### Story: STORY-005 — Show the records\n**Parent feature:** FEAT-004",
        "#### Story: STORY-005 — Show the records\n**Parent feature:** FEAT-004\n"
        "**Implementation Note:**\n- **Contract:** `GET /api/v1/records → 200`")
    assert any("STORY-005 (experience) writes the contract of GET" in d for d in L.divergences(text))
    asserting = _doc().replace("When the person opens it", "When the client calls GET /api/v1/records")
    assert any("send a request to or assert GET" in d for d in L.divergences(asserting))


def test_an_endpoint_has_one_owner():
    text = _doc().replace("`GET /api/v1/records/{id} → 200`", "`POST /api/v1/records → 201`")
    assert any("POST /api/v1/records is the contract of STORY-003, STORY-004" in d
               for d in L.divergences(text))


def test_an_experience_story_must_say_what_it_uses_when_there_is_an_interface():
    assert any("STORY-005 (experience) has no `**Uses:**`" in d
               for d in L.divergences(_doc(uses=False)))
    assert L.divergences(_doc(uses=True)) == []
    ui_only = _doc(order=("e",)).replace("**Uses:** STORY-003, STORY-004", "")
    assert not any("has no `**Uses:**`" in d for d in L.divergences(ui_only))


def test_uses_must_name_a_lower_layer_story():
    bad = _doc().replace("**Uses:** STORY-003, STORY-004", "**Uses:** STORY-003, STORY-099, STORY-005")
    found = L.divergences(bad)
    assert any("STORY-099, which is not a story" in d for d in found)
    assert any("uses STORY-005 (experience)" in d for d in found)


def test_an_application_with_endpoints_needs_a_logging_story():
    assert any("no foundation story for logging" in d for d in L.divergences(_doc(logging=False)))
    no_server = _doc(order=("e",), logging=False)
    assert not any("logging" in d for d in L.divergences(no_server))


def test_dependencies_follow_the_layers_and_only_point_down():
    deps = L.dependencies(_doc())
    assert "STORY-001" not in deps and "STORY-002" not in deps
    assert deps["STORY-003"] == ["STORY-001", "STORY-002"]
    assert deps["STORY-005"] == ["STORY-001", "STORY-002", "STORY-003", "STORY-004"]
    layers = L.story_layers(_doc())
    assert not any(L.points_up(d, k, layers) for k, v in deps.items() for d in v)
    assert L.points_up("STORY-005", "STORY-003", layers)


def test_an_experience_story_that_uses_none_waits_only_for_the_foundation():
    text = _doc().replace("**Uses:** STORY-003, STORY-004", "**Uses:** none")
    assert L.dependencies(text)["STORY-005"] == ["STORY-001", "STORY-002"]
    missing = L.dependencies(_doc(uses=False))
    assert missing["STORY-005"] == ["STORY-001", "STORY-002", "STORY-003", "STORY-004"]


def test_a_backend_only_application_has_no_experience_layer():
    text = _doc(order=("i",))
    assert L.divergences(text) == []
    assert set(L.story_layers(text).values()) == {"foundation", "interface"}


def test_features_sort_by_layer_and_keep_order_within_one():
    feats = [{"feature_key": "FEAT-004"}, {"feature_key": "FEAT-003"},
             {"feature_key": "FEAT-001"}, {"feature_key": "FEAT-009"}, {"feature_key": "FEAT-002"}]
    layers = L.feature_layers(_doc())
    ordered = [f["feature_key"] for f in L.sort_features(feats, layers)]
    assert ordered[:2] == ["FEAT-001", "FEAT-002"]
    assert ordered[2:4] == ["FEAT-003", "FEAT-004"]
    assert ordered[-1] == "FEAT-009"


def test_a_path_has_a_layer_by_where_it_sits():
    f = L.layer_of_path
    assert f("server/app/db.py") == "foundation"
    assert f("server/app/models/birthday.py") == "foundation"
    assert f("server/app/repositories/birthday_repository.py") == "foundation"
    assert f("server/app/errors.py") == "foundation"
    assert f("client/src/api/client.ts") == "foundation"
    assert f("server/app/services/birthday_service.py") == "interface"
    assert f("server/app/api/birthdays.py") == "interface"
    assert f("server/app/schemas/birthday.py") == "interface"
    assert f("client/src/components/Dashboard.tsx") == "experience"
    assert f("client/src/App.tsx") == "experience"
    for none in ("server/tests/test_api.py", "client/package.json", "server/app/__init__.py",
                 "client/src/components/Dashboard.test.tsx", "README.md", "server/app/main.py"):
        assert f(none) is None, none


def test_unowned_files_go_to_the_story_that_owns_their_kind():
    stories = [
        {"story_key": "STORY-001", "title": "Persist records in a relational database",
         "description": "", "acceptance_criteria": ["Records are stored in a table"], "scope_files": []},
        {"story_key": "STORY-002", "title": "Structured logging with a request id",
         "description": "", "acceptance_criteria": [], "scope_files": []},
        {"story_key": "STORY-003", "title": "Create a record", "description": "",
         "acceptance_criteria": [], "scope_files": ["server/app/api/records.py"]},
        {"story_key": "STORY-005", "title": "Show the records", "description": "",
         "acceptance_criteria": ["The records list appears"], "scope_files": []},
    ]
    layers = L.story_layers(_doc())
    inventory = ["server/app/db.py", "server/app/logging.py", "server/app/errors.py",
                 "server/app/api/records.py", "server/app/schemas/other.py",
                 "client/src/components/RecordsList.tsx", "server/tests/test_x.py"]
    got = L.scope_additions(stories, layers, inventory)
    assert "server/app/db.py" in got["STORY-001"]
    assert "server/app/logging.py" in got["STORY-002"]
    assert "server/app/errors.py" in sum(got.values(), [])
    assert got["STORY-005"] == ["client/src/components/RecordsList.tsx"]
    assert "server/app/schemas/other.py" not in sum(got.values(), [])   # no domain match
    assert "server/app/api/records.py" not in sum(got.values(), [])    # already owned


def test_the_already_built_outline_lists_files_by_layer_with_their_names(tmp_path):
    ws = tmp_path
    (ws / "server/app/models").mkdir(parents=True)
    (ws / "server/app/services").mkdir(parents=True)
    (ws / "client/src/components").mkdir(parents=True)
    (ws / "server/app/db.py").write_text("def get_session(db): ...\nclass Engine:\n    def run(self): ...\n")
    (ws / "server/app/services/s.py").write_text("def create(a, b): ...\ndef _hidden(): ...\n")
    (ws / "client/src/components/A.tsx").write_text("export function A() {}\nexport const B = 1\n")
    (ws / "server/tests").mkdir()
    (ws / "server/tests/test_s.py").write_text("def test_a(): ...\n")
    out = L.built_outline(str(ws), 5000)
    assert out.index("foundation:") < out.index("interface:") < out.index("experience:")
    assert "- server/app/db.py: def get_session(db); class Engine: run" in out
    assert "def create(a, b)" in out and "_hidden" not in out
    assert "A; B" in out
    assert "test_s" not in out
    assert L.built_outline(str(ws), 0) == ""
    assert L.built_outline(str(tmp_path / "missing"), 5000) == ""


def test_the_outline_is_cut_to_its_size():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, "server/app/models"))
        for i in range(40):
            open(os.path.join(d, f"server/app/models/m{i}.py"), "w").write("def f(): ...\n")
        out = L.built_outline(d, 300)
    assert len(out) <= 400 and "more files" in out


def test_a_story_is_told_what_exists_only_when_something_does(tmp_path):
    assert L.already_built_block(str(tmp_path), "interface", 5000) == ""
    (tmp_path / "server/app").mkdir(parents=True)
    (tmp_path / "server/app/db.py").write_text("def get_session(): ...\n")
    block = L.already_built_block(str(tmp_path), "interface", 5000)
    assert "Already built" in block and "get_session" in block
    assert L.already_built_block(str(tmp_path), None, 5000) == ""


def test_the_layer_notes_say_what_each_layer_does():
    assert "FOUNDATION" in L.build_note("foundation") and "Nothing is built on it yet" in L.build_note("foundation")
    assert "edit that file" in L.build_note("interface")
    assert "no browser and no HTTP" in L.unit_note("foundation")
    assert "do not test them again" in L.unit_note("interface")
    assert "stand in for the client" in L.unit_note("experience")
    assert L.acceptance_note("foundation") == ""
    assert "contract" in L.acceptance_note("interface") and "No screen" in L.acceptance_note("interface")
    assert "validation rules" in L.acceptance_note("experience")
    assert L.build_note(None) == "" == L.unit_note("") == L.acceptance_note(None)


def test_the_layer_of_a_story_is_read_from_the_workspace_requirements(tmp_path):
    (tmp_path / "docs").mkdir()
    spec = tmp_path / "docs" / "SPEC_REQUIREMENTS.md"
    spec.write_text(_doc())
    assert L.layer_of_story(str(tmp_path), "STORY-003") == "interface"
    assert L.layer_of_story(str(tmp_path), "STORY-1") == "foundation"
    assert L.layer_of_story(str(tmp_path), "STORY-404") is None
    assert L.layer_of_story(str(tmp_path / "none"), "STORY-003") is None


def test_the_report_is_written_and_removed(tmp_path):
    (tmp_path / "docs").mkdir()
    L.write_report(str(tmp_path), ["a is wrong"])
    assert "a is wrong" in (tmp_path / L.REPORT_PATH).read_text()
    L.write_report(str(tmp_path), [])
    assert not (tmp_path / L.REPORT_PATH).exists()


def _screen_doc(*, screen_uses, screen_contract=None, helper_layer="i",
                placement="`server/app/services/portability_service.py`", endpoint_note=""):
    """The records document with one server function no endpoint exposes."""
    helper = _story("STORY-006", "Export records", "FEAT-003" if helper_layer == "i" else "FEAT-001",
                    contract="`export_records_csv(ids: list) -> bytes`")
    helper = helper.rstrip("\n") + f"\n- **Module placement:** {placement}.\n"
    screen = _story("STORY-007", "Export button", "FEAT-004", uses=screen_uses,
                    contract=screen_contract)
    doc = _doc()
    anchor = "### Feature: FEAT-004 — Records screen"
    if helper_layer == "i":
        doc = doc.replace(anchor, helper + "\n" + anchor)
    else:
        doc = doc.replace("### Feature: FEAT-002", helper + "\n### Feature: FEAT-002")
    if endpoint_note:
        doc = doc.replace("`GET /api/v1/records/{id} → 200`",
                          "`GET /api/v1/records/{id} → 200`\n- **Note:** " + endpoint_note)
    return doc + "\n" + screen


def test_a_screen_using_an_interface_function_with_no_endpoint_is_found():
    gaps = L.divergences(_screen_doc(screen_uses=["STORY-006"]))
    assert len(gaps) == 1 and gaps[0].startswith("STORY-007 (experience) needs `export_records_csv`")
    assert "STORY-006" in gaps[0]


def test_a_screen_calling_a_foundation_function_with_no_endpoint_is_found():
    gaps = L.divergences(_screen_doc(
        screen_uses=["STORY-004"], helper_layer="f",
        screen_contract="uses `export_records_csv(ids)` defined by STORY-006"))
    assert len(gaps) == 1 and "`export_records_csv` (STORY-006)" in gaps[0]


def test_a_function_an_endpoint_story_names_is_reachable():
    assert L.divergences(_screen_doc(
        screen_uses=["STORY-006"], endpoint_note="serves `export_records_csv`")) == []


def test_a_function_placed_in_the_client_needs_no_endpoint():
    assert L.divergences(_screen_doc(
        screen_uses=["STORY-006"], placement="`client/src/lib/export.ts`")) == []


def test_an_application_with_no_endpoints_may_call_its_functions():
    doc = _screen_doc(screen_uses=["STORY-006"])
    doc = doc.replace("**Contract:** `POST /api/v1/records → 201`", "**Contract:** `add(x)`")
    doc = doc.replace("**Contract:** `GET /api/v1/records/{id} → 200`", "**Contract:** `get(x)`")
    doc = doc.replace("the client calls POST /api/v1/records", "a record is added")
    assert not [g for g in L.divergences(doc) if "which no endpoint exposes" in g]


def test_the_rule_is_told_to_the_writer_and_both_rewrites():
    from harness import graph, spec_questions

    assert "reaches the server only through an endpoint" in L.instruction()
    assert "endpoint a screen needs" in graph._LAYERING_REVISE_RULE
    assert "endpoint a screen needs" in graph._REQUIREMENTS_REVISE_RULE
    assert "gets no endpoint" in spec_questions._DRAFT_PROMPT


def test_contracts_listed_under_the_line_are_read():
    # lumina run 01a26e0c's rewrite wrote "**Contracts:**" with a list under it
    listed = ("\n  - `POST /api/v1/export` calls `export_records_csv(ids)`"
              "\n  - `POST /api/v1/import` calls `import_records_csv(file)`")
    doc = _doc().replace("**Contract:** `GET /api/v1/records/{id} → 200`",
                         "**Contracts:**" + listed + "\n- **Input:** `ignored_name(x)`")
    st = {s.key: s for s in L.parse(doc).stories}["STORY-004"]
    assert [m for m, _ in st.contracts] == ["POST", "POST"]
    assert "Input" not in "".join(L._CONTRACT_RE.findall(st.text))
    gaps = L.divergences(_screen_doc(screen_uses=["STORY-006"]).replace(
        "- **Contract:** `export_records_csv(ids: list) -> bytes`",
        "- **Contracts:**\n  - `export_records_csv(ids: list) -> bytes`"))
    assert len(gaps) == 1 and "`export_records_csv` (STORY-006)" in gaps[0]


_HELPER = "- **Contract:** `export_records_csv(ids: list) -> bytes`"


@pytest.mark.parametrize("written", [
    "- **Contract**: `export_records_csv(ids)`",
    "- **Contracts:**\n\n  - `export_records_csv(ids)`",
    "- **Contracts:**\n  1. `export_records_csv(ids)`",
    "- **Contracts**:\n  - `export_records_csv(ids)`",
    "- **Contract:**\n  `export_records_csv(ids)`",
    "- **Contract:** `ExportService.export_records_csv(ids)`",
])
def test_a_server_function_is_found_however_its_contract_is_written(written):
    doc = _screen_doc(screen_uses=["STORY-006"])
    assert _HELPER in doc
    gaps = L.divergences(doc.replace(_HELPER, written))
    assert len(gaps) == 1 and "`export_records_csv` (STORY-006)" in gaps[0]


def test_a_field_named_in_a_contract_is_not_a_function():
    doc = _screen_doc(screen_uses=["STORY-006"]).replace(
        _HELPER, "- **Contract:** `Record` model with a nullable `birth_year` column")
    assert L.divergences(doc) == []


def test_a_screen_naming_a_function_without_parentheses_is_found():
    gaps = L.divergences(_screen_doc(screen_uses=["STORY-004"], helper_layer="f",
                                     screen_contract="calls `export_records_csv`"))
    assert len(gaps) == 1
