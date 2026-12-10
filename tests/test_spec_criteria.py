"""A criterion is a title and its steps; spec and story database hold the same one."""

from __future__ import annotations

import os
import sqlite3

import pytest

from harness import spec_criteria, spec_reconciler, story_state

STEPS = "Given x=1\nWhen asked\nThen it returns 200"


@pytest.mark.parametrize("body", [
    "```gherkin\nScenario: A\n  Given x=1\n  When asked\n  Then it returns 200\n```\n",
    "> Scenario: A\n>   Given x=1\n>   When asked\n>   Then it returns 200\n\ntrailing",
    "**Scenario: A**\n```gherkin\nGiven x=1\nWhen asked\nThen it returns 200\n```\n",
    "Scenario: A\n  Given x=1\n  When asked\n  Then it returns 200\n\n**INVEST check:**\n- [x] ok\n",
])
def test_title_and_steps_in_the_markup_specs_use(body):
    assert [(c.title, c.detail) for c in spec_criteria.parse_criteria(body)] == [("A", STEPS)]


def test_one_line_criteria_have_no_steps():
    body = "**Acceptance Criteria:**\n\n- first thing\n- second thing\n"
    assert [(c.title, c.detail) for c in spec_criteria.parse_criteria(body)] == [
        ("first thing", ""), ("second thing", "")]


SPEC = """### Story: STORY-001 — Dashboard

**Acceptance Criteria:**

> ```gherkin
> Scenario: Empty
>   Given no contacts
>   Then the screen says "Nobody"
> ```

---

### Enabler Story: STORY-NFR-002 — Validation

**Acceptance Criteria:**

```gherkin
Scenario: Bad input rejected
  Given name=""
  Then the API returns 422
```
"""


def _workspace(tmp_path, spec=SPEC):
    ws = str(tmp_path / "app")
    os.makedirs(os.path.join(ws, "docs"))
    path = os.path.join(ws, "docs", "SPEC_REQUIREMENTS.md")
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(spec)
    app = story_state.app_name_for_workspace(ws)
    conn = story_state.open_story_db(workspace_path=ws)
    spec_reconciler.reconcile_workspace_from_spec(conn, app, path)
    return ws, app, conn, path


def _all(conn, app):
    return {a["ac_key"]: a for s in story_state.list_stories(conn, app)
            for a in story_state.list_acceptance_criteria(conn, app, s["id"])}


def test_reconcile_stores_the_steps(tmp_path):
    _, app, conn, _ = _workspace(tmp_path)
    assert _all(conn, app)["STORY-001.AC-1"]["detail"] == (
        'Given no contacts\nThen the screen says "Nobody"')
    conn.close()


def test_a_policy_copy_takes_the_policy_storys_steps(tmp_path):
    ws, app, conn, path = _workspace(tmp_path)
    story = next(s for s in story_state.list_stories(conn, app)
                 if s["story_key"] == "STORY-001")
    story_state.create_acceptance_criteria(conn, app, story["id"], [
        {"ac_key": "STORY-001.AC-2", "ordinal": 1,
         "text": "[NFR:NFR-002] Bad input rejected"},
        {"ac_key": "STORY-001.AC-3", "ordinal": 2,
         "text": "[NFR:NFR-002] A paraphrase the spec never states"},
    ])

    report = spec_criteria.sync_from_spec(conn, app, path)

    assert "422" in _all(conn, app)["STORY-001.AC-2"]["detail"]
    assert report.not_in_spec == ["STORY-001.AC-3"]
    conn.close()


def test_both_directions_of_drift_are_reported(tmp_path):
    _, app, conn, path = _workspace(tmp_path)
    with open(path, encoding="utf-8") as fh:
        spec = fh.read()
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(spec.replace("Scenario: Empty", "Scenario: Renamed"))

    report = spec_criteria.sync_from_spec(conn, app, path)

    assert report.not_in_spec == ["STORY-001.AC-1"]
    assert report.not_in_db == ["STORY-001: Renamed"]
    assert _all(conn, app)["STORY-001.AC-1"]["detail"] == ""
    conn.close()


def test_unmatched_rows_are_reported_once_per_change(tmp_path, caplog):
    import logging

    ws, app, conn, path = _workspace(tmp_path)
    conn.close()
    with open(path, encoding="utf-8") as fh:
        spec = fh.read()
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(spec.replace("Scenario: Empty", "Scenario: Renamed"))
    spec_criteria._last_drift.pop(ws, None)

    with caplog.at_level(logging.WARNING, logger=spec_criteria.logger.name):
        spec_criteria.sync_workspace(ws)
        first = [r for r in caplog.records if "[criteria]" in r.getMessage()]
        caplog.clear()
        spec_criteria.sync_workspace(ws)
        again = [r for r in caplog.records if "[criteria]" in r.getMessage()]

    assert first and not again


def test_changed_steps_are_classified_afresh(tmp_path):
    _, app, conn, path = _workspace(tmp_path)
    ac = _all(conn, app)["STORY-001.AC-1"]
    story_state.add_ac_checks(conn, app, ac["id"], {"screen"})
    story_state.set_criterion_detail(conn, app, ac["id"], "Then something else")
    assert _all(conn, app)["STORY-001.AC-1"]["checks"] == set()
    conn.close()


def test_a_database_from_before_gets_its_steps(tmp_path):
    ws, app, conn, _ = _workspace(tmp_path)
    conn.execute("ALTER TABLE acceptance_criteria DROP COLUMN detail")
    conn.execute("ALTER TABLE acceptance_criteria DROP COLUMN manual")
    conn.execute("UPDATE schema_meta SET value = '7' WHERE key = 'schema_version'")
    conn.commit()
    conn.close()

    report = spec_criteria.sync_workspace(ws)

    assert report is not None and report.updated == 2
    raw = sqlite3.connect(os.environ["TEANE_STATE_DB"])
    assert raw.execute(
        "SELECT value FROM schema_meta WHERE key = 'schema_version'"
    ).fetchone()[0] == str(story_state.SCHEMA_VERSION)
    raw.close()


def _change(new, title="Empty"):
    return {("STORY-001", title): new}


def test_rewrite_keeps_the_quoting_and_line_endings():
    spec = SPEC.replace("\n", "\r\n")
    new, applied, refused = spec_criteria.rewrite(
        spec, _change('Given no contacts\nWhen it loads\nThen the screen says "Nobody"'))
    assert not refused and applied == {("STORY-001", "Empty"): "Empty"}
    assert '>   When it loads\r\n>   Then the screen says "Nobody"\r\n> ```' in new
    assert new.count("\r\n") == new.count("\n")


@pytest.mark.parametrize("new,why", [
    ("Given no contacts\nThen the screen says nothing", "drops"),
    ('Given no contacts\nWhen it says "Nobody"', "expects less"),
    ('Then the screen says "Nobody"\n```', "every line must be"),
    ('Then the screen says "Nobody"\nScenario: Sneaked in', "every line must be"),
])
def test_rewrite_refusals(new, why):
    text, applied, refused = spec_criteria.rewrite(SPEC, _change(new))
    assert text == SPEC and not applied
    assert why in refused[("STORY-001", "Empty")]


@pytest.mark.parametrize("detail", [
    "Given rows\n| a |\n| 1 |\nThen ok",
    "Then the file holds:\n  - TEL when present\n  - EMAIL when present",
])
def test_steps_with_more_than_step_lines_are_never_rewritten(detail):
    old = spec_criteria.Criterion("T", detail, 0, 4)
    assert "more than" in spec_criteria.rewrite_refusal(old, "Given TEL EMAIL\nThen ok")


@pytest.mark.parametrize("before,after,why", [
    ("Then the Email button is not visible", "Then the Email button is visible", "negation"),
    ("Then each entry has a VCARD block", "Then each entry has a block", "VCARD"),
])
def test_rewrite_may_not_flip_or_drop(before, after, why):
    old = spec_criteria.Criterion("T", before, 0, 1)
    assert why in spec_criteria.rewrite_refusal(old, after)


def test_unknown_story_or_title_is_refused():
    _, applied, refused = spec_criteria.rewrite(
        SPEC, {("STORY-009", "Empty"): "Then x", ("STORY-001", "Nope"): "Then x"})
    assert not applied and len(refused) == 2


# ---------------------------------------------------------------------------
# Policy copies (ADR-0004)
# ---------------------------------------------------------------------------

POLICY_SPEC = """### Story: STORY-001 — Dashboard

**Acceptance Criteria:**

```gherkin
Scenario: Empty
  Then the screen says "Nobody"
```

---

### Story: STORY-002 — Directory

**Acceptance Criteria:**

```gherkin
Scenario: Listed
  Then the screen lists each person
```

---

### Enabler Story: STORY-NFR-004 — Time zones

**Class:** constraint

**Acceptance Criteria:**

```gherkin
Scenario: Invalid timezone rejected
  Given the header is "Invalid/Zone"
  Then the dashboard shows "invalid_timezone"

Scenario: Missing header uses saved timezone
  Then the saved zone is used
```
"""


def _with_policy_copies(tmp_path):
    """Two screen stories that decomposition folded the policy into, in its own
    words, then reconciled."""
    ws = str(tmp_path / "app")
    os.makedirs(os.path.join(ws, "docs"))
    os.makedirs(os.path.join(ws, "client", "src"))
    path = os.path.join(ws, "docs", "SPEC_REQUIREMENTS.md")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(POLICY_SPEC)
    app = story_state.app_name_for_workspace(ws)
    conn = story_state.open_story_db(workspace_path=ws)
    story_state.ensure_feature(conn, app, "core", name="Core", description="d")
    story_state.create_stories(conn, app, [{
        "title": title, "feature": "core", "depends_on": [],
        "scope_files": ["client/src/Page.tsx"],
        "acceptance_criteria": [own, "[NFR:NFR-004] The zone header wins"],
    } for title, own in (("Dashboard", "Empty"), ("Directory", "Listed"))])
    spec_reconciler.reconcile_workspace_from_spec(
        conn, app, path, embed_constraint_nfrs=True)
    return ws, app, conn, path


def test_copies_carry_the_specifications_criteria(tmp_path):
    _, app, conn, path = _with_policy_copies(tmp_path)
    for story in ("STORY-001", "STORY-002"):
        copies = [a for k, a in _all(conn, app).items()
                  if k.startswith(story) and a["text"].startswith("[NFR:")]
        assert [a["text"] for a in copies] == [
            "[NFR:NFR-004] Invalid timezone rejected",
            "[NFR:NFR-004] Missing header uses saved timezone"]
        assert all(a["detail"] for a in copies)
    report = spec_criteria.sync_from_spec(conn, app, path)
    assert not report.not_in_spec and not report.not_in_db
    conn.close()


def test_a_second_reconcile_changes_nothing(tmp_path):
    _, app, conn, path = _with_policy_copies(tmp_path)
    before = [a["text"] for a in _all(conn, app).values()]
    spec_reconciler.reconcile_workspace_from_spec(
        conn, app, path, embed_constraint_nfrs=True)
    assert [a["text"] for a in _all(conn, app).values()] == before
    conn.close()


def test_a_missing_copy_is_reported(tmp_path):
    _, app, conn, path = _with_policy_copies(tmp_path)
    conn.execute("DELETE FROM acceptance_criteria WHERE ac_key = 'STORY-001.AC-3'")
    conn.commit()
    assert spec_criteria.sync_from_spec(conn, app, path).not_in_db == [
        "STORY-001: [NFR:NFR-004] Missing header uses saved timezone"]
    conn.close()


def test_test_writers_get_the_copied_steps(tmp_path):
    from harness import acceptance_gen
    ws, _, conn, _ = _with_policy_copies(tmp_path)
    conn.close()
    text = acceptance_gen._story_criteria_text(ws, "STORY-002")
    assert "Scenario: Listed" in text
    assert '[NFR:NFR-004] Invalid timezone rejected\n  Given the header is "Invalid/Zone"' in text


def test_a_policy_criterion_owes_one_screen_check(tmp_path):
    from harness import screen_criteria
    ws, app, conn, _ = _with_policy_copies(tmp_path)
    conn.close()

    screen = screen_criteria.sync_checks(
        ws, declared={"STORY-002.AC-2": {"screen"}})

    # "Invalid timezone rejected" names the dashboard: checked on one copy only.
    assert "STORY-001.AC-2" in screen and "STORY-002.AC-2" not in screen
    conn = story_state.open_story_db(workspace_path=ws)
    assert _all(conn, app)["STORY-002.AC-2"]["checks"] == {"api"}
    conn.close()


def test_the_planner_embeds_the_specifications_titles():
    from harness import decomposition
    titles = decomposition.nfr_policy_titles(POLICY_SPEC)
    assert titles["NFR-004"] == [
        "Invalid timezone rejected", "Missing header uses saved timezone"]
    keys, stories = decomposition._embed_constraint_nfrs(
        ["STORY-001", "STORY-NFR-004"],
        [{"title": "Dashboard", "scope_files": ["a.py"], "acceptance_criteria": ["Empty"]},
         {"title": "Time zones", "scope_files": ["a.py"],
          "acceptance_criteria": ["The zone header wins"]}],
        enabled=True, nfr_class_by_key={"NFR-004": "constraint"},
        policy_titles=titles)
    assert keys == ["STORY-001"]
    assert stories[0]["acceptance_criteria"] == [
        "Empty", "[NFR:NFR-004] Invalid timezone rejected",
        "[NFR:NFR-004] Missing header uses saved timezone"]


COPIED_INTO_STORY = """### Story: STORY-001 — Settings

**Acceptance Criteria:**

```gherkin
Scenario: [NFR:NFR-009] Input is rendered as text
  Given a note "<script>"
  Then the screen shows it literally

Scenario: Invalid timezone rejected
  When I update timezone to "Invalid/Zone"
  Then the saved timezone is unchanged
```

---

### Enabler Story: STORY-NFR-004 — Time zones

**Acceptance Criteria:**

```gherkin
Scenario: Invalid timezone rejected
  Given the header is "Invalid/Zone"
  Then the dashboard shows "invalid_timezone"
```
"""


def test_a_policy_criterion_written_into_a_story_keeps_its_steps(tmp_path):
    """A spec may fold an NFR into a functional story and drop its NFR story."""
    _, app, conn, path = _workspace(tmp_path, COPIED_INTO_STORY)

    report = spec_criteria.sync_from_spec(conn, app, path)

    first = _all(conn, app)["STORY-001.AC-1"]
    assert "shows it literally" in first["detail"]
    assert not report.not_in_spec and not report.not_in_db
    conn.close()


def test_same_title_as_a_policy_does_not_borrow_its_steps(tmp_path):
    """lumina: STORY-013 and NFR-004 both have "Invalid timezone rejected"."""
    _, app, conn, path = _workspace(tmp_path, COPIED_INTO_STORY)
    story = next(s for s in story_state.list_stories(conn, app)
                 if s["story_key"] == "STORY-001")
    story_state.create_acceptance_criteria(conn, app, story["id"], [{
        "ac_key": "STORY-001.AC-3", "ordinal": 2,
        "text": "[NFR:NFR-004] Invalid timezone rejected"}])

    spec_criteria.sync_from_spec(conn, app, path)

    rows = _all(conn, app)
    assert "saved timezone is unchanged" in rows["STORY-001.AC-2"]["detail"]
    assert '"invalid_timezone"' in rows["STORY-001.AC-3"]["detail"]
    conn.close()


# ---------------------------------------------------------------------------
# Review of cf14b7b
# ---------------------------------------------------------------------------

TWO_STORIES = SPEC + """
### Story: STORY-003 — Import

**Acceptance Criteria:**

- **Scenario: Oversized file is rejected**
- Given an import file exceeds 5 MB
- When the endpoint validates the file
- Then the system returns HTTP 400 with error code `INVALID_FILE`
"""


def test_one_change_that_cannot_be_written_leaves_the_others_in(monkeypatch):
    # One failed read-back cancelled every change of the call.
    real = spec_criteria._read_back
    calls = {"n": 0}

    def flaky(text):
        calls["n"] += 1
        out = real(text)
        if "When it loads" in text and "Then it says" in text:
            return out + [("BROKEN", [])]
        return out

    monkeypatch.setattr(spec_criteria, "_read_back", flaky)
    text, applied, refused = spec_criteria.rewrite(TWO_STORIES, {
        ("STORY-001", "Empty"): 'Given no contacts\nWhen it loads\nThen it says "Nobody"',
        ("STORY-003", "Oversized file is rejected"):
            "Given an import file exceeds 5 MB\nWhen the endpoint validates the upload\n"
            "Then the system returns HTTP 400 with error code `INVALID_FILE`",
    })
    assert list(applied) == [("STORY-003", "Oversized file is rejected")]
    assert "read back" in refused[("STORY-001", "Empty")]
    assert "validates the upload" in text and "When it loads" not in text


def test_a_rewrite_may_not_add_a_second_scenario():
    # lumina 01a25661, STORY-010: two Given/When/Then blocks under one title
    # were written and the finding marked fixed.
    old = spec_criteria.Criterion(
        "Oversized or non-UTF-8 file is rejected",
        "Given an import file exceeds 5 MB\nWhen the endpoint validates the file\n"
        "Then the system returns HTTP 400 with error code `INVALID_FILE`")
    two = old.detail + ("\nGiven an import file is not UTF-8 encoded\nWhen the endpoint "
                        "validates the file\nThen the system returns HTTP 400 with error "
                        "code `INVALID_FILE`")
    assert "more than one scenario" in spec_criteria.rewrite_refusal(old, two)
    assert spec_criteria.correction_refusal(old, two)
    # A criterion that already had two keeps being allowed two.
    assert spec_criteria.scenarios(two.split("\n")) == 2
    assert "more than one scenario" not in spec_criteria.rewrite_refusal(
        spec_criteria.Criterion("t", two), two.replace("is not UTF-8", "is not UTF-8 text"))


def test_quote_marks_alone_are_not_a_rewrite():
    old = spec_criteria.Criterion("T", "Given no contacts\nThen the screen says Nobody")
    assert "only quote marks" in spec_criteria.rewrite_refusal(
        old, 'Given no contacts\nThen the screen says "Nobody"')


@pytest.mark.parametrize("detail, new, why", [
    # A value the example or its expected result already holds may be the
    # right one; the confirming reading judges whether the title is still
    # tested (review of cf14b7b: refusing it contradicted the prompt).
    ("Given a limit of 500\nWhen 700 are sent\nThen error 'over 600' is shown",
     "Given a limit of 600\nWhen 700 are sent\nThen error 'over 600' is shown", ""),
    ("Given a record `date=2026-02-30`\nWhen it is saved\nThen the stored date is 2026-02-28",
     "Given a record `date=2026-02-28`\nWhen it is saved\nThen the stored date is 2026-02-28",
     ""),
    ("Given a record owned by u_alice\nWhen user u_bob sends `DELETE /records/r1`\nThen HTTP 204",
     "Given a record owned by u_alice\nWhen user u_alice sends `DELETE /records/r1`\nThen HTTP 204",
     ""),
    # A field name in JSON is wording too.
    ('Given a body `{"name": "Bob"}`\nWhen it is posted\nThen HTTP 201',
     'Given a body `{"nick": "Bob"}`\nWhen it is posted\nThen HTTP 201', "field name"),
    # A word ending a path is the route unless the example names it as a
    # record or the value carries a digit.
    ("Given x\nWhen the user sends `GET /contacts/export`\nThen HTTP 200",
     "Given x\nWhen the user sends `GET /contacts/import`\nThen HTTP 200", "names the route"),
    ("Given user `bobby`\nWhen the user sends `GET /users/bobby/contacts`\nThen HTTP 200",
     "Given user `alice`\nWhen the user sends `GET /users/alice/contacts`\nThen HTTP 200", ""),
    # A status after "status is" is a status.
    ("Given x\nWhen the user sends `GET /items/400`\nThen the response status is 400",
     "Given x\nWhen the user sends `GET /items/401`\nThen the response status is 401",
     "expected result"),
    # A field name is wording.
    ("Given a contact `id=bc2`\nWhen deleted\nThen HTTP 204",
     "Given a contact `name=bc2`\nWhen deleted\nThen HTTP 204", "field name"),
    # A part of the path that names the route is the request.
    ("Given x\nWhen the user sends `GET /api/v1/birthdays/bc2`\nThen HTTP 200",
     "Given x\nWhen the user sends `GET /api/v1/contacts/bc2`\nThen HTTP 200", "names the route"),
    ("Given x\nWhen the user sends `GET /api/v1/birthdays`\nThen HTTP 200",
     "Given x\nWhen the user sends `GET /api/v2/birthdays`\nThen HTTP 200", "names the route"),
    # A setting flips behaviour.
    ("Given x\nWhen the user sends `DELETE /x/bc2?permanent=true`\nThen HTTP 204",
     "Given x\nWhen the user sends `DELETE /x/bc2?permanent=false`\nThen HTTP 204", "setting"),
    # The record named last in a path is a value.
    ("Given a contact `id=aaa1`\nWhen the user sends `GET /api/v1/birthdays/bad`\nThen HTTP 404",
     "Given a contact `id=aaa1`\nWhen the user sends `GET /api/v1/birthdays/zzz9`\nThen HTTP 404",
     ""),
    # An HTTP status is never carried through from the input.
    ("Given 400 contacts\nWhen the list loads\nThen HTTP 400 is returned",
     "Given 300 contacts\nWhen the list loads\nThen HTTP 400 is returned", ""),
    ("Given 400 contacts\nWhen the list loads\nThen HTTP 400 is returned",
     "Given 300 contacts\nWhen the list loads\nThen HTTP 300 is returned", "beyond the input"),
])
def test_input_corrections_change_values_not_the_request(detail, new, why):
    refusal = spec_criteria.input_correction_refusal(
        spec_criteria.Criterion(title="t", detail=detail), new)
    if why:
        assert why in refusal
    else:
        assert refusal == ""


def test_a_one_line_criterion_has_its_own_correction_rule():
    old = spec_criteria.Criterion("Returns HTTP 400 for a 2010 birth year")
    refuse = spec_criteria.one_line_correction_refusal
    assert refuse(old, "Returns HTTP 200 for a 2010 birth year") == ""
    assert "one line" in refuse(old, "Given x\nThen y")
    assert "fewer exact values" in refuse(old, "Returns an error")
    assert "changes nothing" in refuse(old, "Returns  HTTP 400 for a 2010 birth year")
    assert spec_criteria.correction_refusal(old, "Returns HTTP 200 for a 2010 birth year") == ""


def test_a_title_two_criteria_share_is_not_rewritten():
    spec = SPEC.replace('>   Then the screen says "Nobody"\n',
                        '>   Then the screen says "Nobody"\n> Scenario: Empty\n>   Given none\n'
                        '>   Then it is blank\n')
    _, applied, refused = spec_criteria.rewrite(
        spec, _change('Given no contacts\nWhen it loads\nThen the screen says "Nobody"'))
    assert not applied and "more than one criterion" in refused[("STORY-001", "Empty")]


HAND = """# Spec

### Story: STORY-001 — A

- one

## 9. Checked by hand

Ask Sam before release.

The build does not test these. Check them yourself before release.

| Story | Criterion | Kind | Why |
| --- | --- | --- | --- |
| STORY-001 | one | external-service | needs Stripe |
|  | Both rules hold | open-contradiction | person's row |

Signed off by QA.

# Appendix

Keep me.
"""


def test_the_by_hand_table_keeps_what_a_person_wrote():
    rows = spec_criteria.parse_hand_checks(HAND)
    # A row with an empty Story cell is a row.
    assert spec_criteria.HandCheck("", "Both rules hold", "open-contradiction",
                                   "person's row") in rows
    written = spec_criteria.write_hand_checks(
        HAND, rows + [spec_criteria.HandCheck("STORY-001", "two", "other-platform", "iOS")])
    assert "## 9. Checked by hand" in written
    assert "Ask Sam before release." in written and "Signed off by QA." in written
    assert "# Appendix\n\nKeep me." in written
    assert written.count("Check them yourself") == 1
    assert len(spec_criteria.parse_hand_checks(written)) == 3
    # With no rows, the person's words stay and the table goes.
    empty = spec_criteria.write_hand_checks(HAND, [])
    assert "Ask Sam" in empty and "| STORY-001" not in empty and "# Appendix" in empty


def test_numbered_traceability_matrix_is_where_the_table_goes():
    spec = "# Spec\n\n### Story: STORY-001 — A\n\n- one\n\n## 8. Traceability Matrix\n\n| a |\n"
    written = spec_criteria.write_hand_checks(
        spec, [spec_criteria.HandCheck("STORY-001", "one", "other-platform", "iOS")])
    assert written.index("## Checked by hand") < written.index("## 8. Traceability Matrix")


def test_the_fingerprint_is_not_part_of_the_databases_mark():
    why = spec_criteria.with_hand_fingerprint("turns 17", "0123abcd")
    assert spec_criteria.hand_fingerprint(why) == "0123abcd"
    assert spec_criteria.with_hand_fingerprint(why, "ffffffff").endswith("[as checked: ffffffff]")
    assert why.count("[as checked") == 1


@pytest.mark.parametrize("heading", [
    "## Assumptions and Dependencies", "## 9. Assumptions and Dependencies",
    "## 9 Assumptions", "## 4.2. Assumptions"])
def test_section_re_reads_numbered_headings(heading):
    text = f"# T\n\n{heading}\n\n- ASM-001: x\n\n## Next\n"
    match = spec_criteria.section_re("Assumptions", exact=False).search(text)
    assert match and "ASM-001" in match.group(0) and "Next" not in match.group(0)


def test_a_one_line_sentence_criterion_can_be_corrected():
    old = spec_criteria.Criterion(
        "Given a contact born 1990-03-14, when today is 2026-03-14, then the age shown is 35", "")
    new = "Given a contact born 1990-03-14, when today is 2026-03-14, then the age shown is 36"
    assert spec_criteria.one_line_correction_refusal(old, new) == ""
    plain = spec_criteria.Criterion("The age shown is 35", "")
    assert "stay one line" in spec_criteria.one_line_correction_refusal(
        plain, "Given a contact, then the age shown is 36")


HAND_SECTION = """# Spec

## Checked by hand

The build does not test these. Check them yourself before release.

| Story | Criterion | Kind | Why |
| --- | --- | --- | --- |
| STORY-001 | A | usability | needs people |

### Sub-notes

| Device | OS |
| --- | --- |
| phone | iOS |
"""


def test_a_persons_own_table_in_the_section_is_not_rows():
    rows = spec_criteria.parse_hand_checks(HAND_SECTION)
    assert [(r.story_key, r.title) for r in rows] == [("STORY-001", "A")]


def test_the_table_comes_back_where_it_was_and_keeps_a_persons_notes():
    empty = spec_criteria.write_hand_checks(HAND_SECTION, [])
    assert "| STORY-001 |" not in empty and "### Sub-notes" in empty and "| phone | iOS |" in empty
    again = spec_criteria.write_hand_checks(
        empty, [spec_criteria.HandCheck("STORY-002", "B", "usability", "x")])
    assert again.index("| STORY-002 |") < again.index("### Sub-notes")
    assert spec_criteria.parse_hand_checks(again) == [
        spec_criteria.HandCheck("STORY-002", "B", "usability", "x")]


# Review of the spec check, 2026-12-09.

sc = spec_criteria

_OLD = sc.Criterion(
    "Missing", "- Given no contact exists with `id=missing-id`\n"
    "- When the client sends `GET /api/v1/birthdays/missing-id`\n"
    "- Then the response status is 404")
_UUID = "11111111-1111-4111-8111-111111111111"
_NEW = _OLD.detail.replace("missing-id", _UUID)


@pytest.mark.parametrize("new", [_NEW, _NEW.replace("`", ""), _NEW.replace("`", "") + "."])
def test_an_input_correction_may_drop_backticks_and_a_full_stop(new):
    assert sc.input_correction_refusal(_OLD, new) == ""


def test_dropping_backticks_does_not_let_a_status_change_through():
    assert sc.input_correction_refusal(_OLD, _NEW.replace("`", "").replace("404", "410"))


_ONE_LINE = ("# S\n\n### Story: STORY-001 — A\n\n**Acceptance Criteria:**\n\n"
             "> - Age filter returns contacts aged 18 to 30\n- Other returns 5 items\n")


@pytest.mark.parametrize("new", [
    "- Age filter returns contacts aged 18 to 31",
    "**Age filter returns contacts aged 18 to 31**",
    "Age filter returns contacts aged 18 to 31"])
def test_a_one_line_correction_is_written_once_in_a_blockquote(new):
    text, applied, refused = sc.rewrite(
        _ONE_LINE, {("STORY-001", "Age filter returns contacts aged 18 to 30"): new},
        refusal=sc.one_line_correction_refusal)
    assert not refused
    assert "> - Age filter returns contacts aged 18 to 31" in text and "- - " not in text


def test_a_hand_table_with_a_restyled_header_is_still_the_table():
    spec = ("# S\n\n## Checked by hand\n\n| **Story ID** | **Criterion** | **Kind** | **Why** |\n"
            "| --- | --- | --- | --- |\n| STORY-001 | x | open-contradiction | y |\n")
    assert [r.title for r in sc.parse_hand_checks(spec)] == ["x"]
    out = sc.write_hand_checks(spec, [])
    assert out.count("| Story") + out.count("Story ID") == 0 or "STORY-001" not in out


def test_steps_cut_short_by_a_code_block_are_not_rewritten():
    spec = ("### Story: STORY-001 — A\n\n**Acceptance Criteria:**\n\n- **Scenario: Create**\n"
            "  - Given the request body:\n    ```json\n    {\"a\": 1}\n    ```\n"
            "  - When it is sent\n  - Then 201\n")
    _text, applied, refused = sc.rewrite(spec, {("STORY-001", "Create"): "- Given a body\n- When sent\n- Then 202"})
    assert not applied and "code block" in " ".join(refused.values())


class TestSectionReFences:
    """A heading inside a code block is not a heading."""

    def test_heading_in_code_block_does_not_end_the_section(self):
        text = ("## Checked by hand\n\nkept\n\n```\n## not a heading\n# nor this\n```\n\n"
                "tail\n\n## Next\n\nother\n")
        found = sc.section_re("Checked by hand").search(text)
        assert found is not None
        assert "not a heading" in found.group(0) and "tail" in found.group(0)
        assert "other" not in found.group(0)
        assert text[found.start():found.end()] == found.group(0)

    def test_heading_in_code_block_does_not_start_a_section(self):
        text = "## Intro\n\n```\n## Checked by hand\nx\n```\n\n## Next\n"
        assert sc.section_re("Checked by hand").search(text) is None
        assert sc.section_re("Checked by hand").sub("", text) == text

    def test_sub_removes_only_real_sections(self):
        text = ("## A\n\n~~~\n## Assumptions\n~~~\n\n## Assumptions\n\ngone\n\n## B\n\nstays\n")
        out = sc.section_re("Assumptions", exact=False).sub("", text)
        assert "gone" not in out and "stays" in out and "~~~" in out


# Review of b52d2fa: one stray fence hid every later section.

_TABLE = ("## Checked by hand\n\n| Story | Criterion | Kind | Why |\n|---|---|---|---|\n"
          "| STORY-001 | Empty | open-contradiction | why |\n")


@pytest.mark.parametrize("stray", [
    "``` inline ``` is how code is quoted here.",
    "```",
    "> ```\n> quoted and never closed",
    "```\n\ntext\n\n```gherkin\n# a comment\n```",
])
def test_a_stray_fence_does_not_hide_later_sections(stray):
    spec = f"# Spec\n\n## Notes\n\n{stray}\n\n## Assumptions\n\n- one\n\n{_TABLE}"
    assert [r.title for r in spec_criteria.parse_hand_checks(spec)] == ["Empty"]
    assert spec_criteria.section_re("Assumptions").search(spec)
    assert spec_criteria.write_hand_checks(spec, []).count("## Checked by hand") == 0


def test_a_heading_in_a_closed_block_is_still_no_heading():
    spec = "## Notes\n\n```gherkin\n## Assumptions\n```\n\n> ```\n> ## Assumptions\n> ```\n"
    assert spec_criteria.section_re("Assumptions").search(spec) is None


def test_a_stray_fence_before_a_bare_block_hides_nothing():
    spec = f"## Notes\n\n```\n\n{_TABLE}\n## Layout\n\n```\n  app/\n```\n"
    assert [r.title for r in spec_criteria.parse_hand_checks(spec)] == ["Empty"]
    assert spec_criteria.section_re("Layout").search(spec)


def test_an_unclosed_gherkin_block_hides_nothing():
    spec = ("## Stories\n\n```gherkin\nGiven a task\n\n"
            f"{_TABLE}\n## Layout\n\n```\n  app/\n```\n")
    assert [r.title for r in spec_criteria.parse_hand_checks(spec)] == ["Empty"]
    assert spec_criteria.section_re("Layout").search(spec)


def test_a_markdown_block_keeps_its_headings_beside_a_stray_fence():
    spec = "## A\n\n```markdown\n## Example\n```\n\nThen:\n\n```\n"
    assert not spec_criteria.section_re("Example").search(spec)


def test_the_table_is_not_written_into_a_code_block():
    spec = "## S\n\n```\n## Traceability matrix\n```\n\n## Traceability matrix\n\n| a |\n"
    written = spec_criteria.write_hand_checks(
        spec, [spec_criteria.HandCheck("STORY-001", "Empty", "load-at-scale", "500 users")])
    assert len(spec_criteria.parse_hand_checks(written)) == 1
    assert written.index("## Checked by hand") > written.index("```\n\n")


def test_a_fold_on_an_unmatched_story_does_not_drop_the_policy_story(tmp_path):
    # The standalone NFR story was dropped because some stored story carried
    # its criteria, even one no spec story matched: its requirement was left
    # uncovered.
    ws = str(tmp_path / "app")
    os.makedirs(os.path.join(ws, "docs"))
    path = os.path.join(ws, "docs", "SPEC_REQUIREMENTS.md")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(POLICY_SPEC)
    app = story_state.app_name_for_workspace(ws)
    conn = story_state.open_story_db(workspace_path=ws)
    story_state.ensure_feature(conn, app, "other", name="Other", description="d")
    story_state.create_stories(conn, app, [{
        "title": "Zebra migration", "feature": "other", "depends_on": [],
        "scope_files": [],
        "acceptance_criteria": ["Herd moved", "[NFR:NFR-004] The zone header wins"],
    }])
    spec_reconciler.reconcile_workspace_from_spec(
        conn, app, path, embed_constraint_nfrs=True)
    assert "STORY-NFR-004" in [s["story_key"] for s in story_state.list_stories(conn, app)]
    conn.close()
