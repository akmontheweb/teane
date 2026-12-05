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
