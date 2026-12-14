"""The requirements the review listed as dropped are read back after its
rewrite, asked for again once, and recorded if still missing
(lumina 01a26e6a: 4 of 15 left half done, and nothing said so)."""
from __future__ import annotations

import asyncio
import json

import pytest

from harness import graph, spec_dropped
from harness.gateway import NodeRole
from harness.graph import review_and_revise_spec

SPEC = """# Spec

## 3. Actions

### Story: STORY-001 — Greet

**Acceptance Criteria:**

- **Scenario: Email greeting**
- Given a contact with an email
- When Email is chosen
- Then a greeting is filled in
"""
PRODUCT = "Every action opens with a greeting filled in. Export and import contacts."
ITEMS = ["greeting template for messages", "export/import round trip"]
CRITIQUE = json.dumps({"dropped_requirements": ITEMS, "followup_questions": []})
REVISED = SPEC + "- And a contact can be exported and imported\n"
RESTORED = REVISED + "- And a message opens with the greeting filled in\n"


class _Resp:
    def __init__(self, content: str) -> None:
        self.content = content
        self.usage = None


class _Gateway:
    """The reviewer answers with the critique, then with ``checks`` in turn;
    the planner with ``rewrites`` in turn."""

    def __init__(self, checks: list[str], rewrites: list[str], critique: str = CRITIQUE) -> None:
        self._reviewer = [critique, *checks]
        self._planner = list(rewrites)
        self.calls: list[tuple[object, str]] = []

    async def dispatch(self, messages, role, budget_remaining_usd, **_kw):
        self.calls.append((role, str(messages[-1]["content"])))
        queue = self._reviewer if role == NodeRole.DOC_REVIEWER else self._planner
        return _Resp(queue.pop(0)), budget_remaining_usd - 0.01

    def of(self, role) -> list[str]:
        return [prompt for r, prompt in self.calls if r == role]


def _missing(*absent: str) -> str:
    return json.dumps({"items": [{"n": n, "missing": m} for n, m in enumerate(absent, 1)]})


class _Config:
    spec_layering_rewrite_passes = 0


def _run(tmp_path, monkeypatch, gateway, *, config=None, product=PRODUCT):
    monkeypatch.setattr(graph, "get_gateway_config", lambda: config or _Config())
    spec = tmp_path / "SPEC_REQUIREMENTS.md"
    spec.write_text(SPEC)
    result = asyncio.run(review_and_revise_spec(
        str(spec), "REQUIREMENTS", gateway=gateway, budget_remaining_usd=1.0,
        user_goal="build it", original_product_spec=product))
    review = (tmp_path / "SPEC_REQUIREMENTS_REVIEW.md").read_text()
    return spec.read_text(), review, result


def test_what_the_rewrite_left_out_is_asked_for_and_written(tmp_path, monkeypatch):
    gw = _Gateway([_missing("the message greeting", ""), _missing("", "")],
                  [REVISED, RESTORED])
    written, review, result = _run(tmp_path, monkeypatch, gw)

    assert written == RESTORED.strip()
    assert result["revised"] and result["dropped_still_missing"] == []
    assert "All 2 listed item(s) are stated" in review
    restore = gw.of(NodeRole.PLANNING)[1]
    wanted = restore.split("## Still missing from the requirements\n")[1].split("\n\n")[0]
    assert wanted == "- greeting template for messages — still missing: the message greeting"
    assert "Never change a rule to fit an example" in restore
    assert PRODUCT in restore
    # Both checks read the whole list against the document of the moment.
    first, second = gw.of(NodeRole.DOC_REVIEWER)[1:]
    assert all(item in first and item in second for item in ITEMS)
    assert "a message opens with" not in first and "a message opens with" in second
    assert result["new_budget_usd"] == pytest.approx(1.0 - 0.05)


def test_nothing_is_rewritten_when_everything_was_restored(tmp_path, monkeypatch):
    gw = _Gateway([_missing("", "")], [REVISED])
    written, review, result = _run(tmp_path, monkeypatch, gw)

    assert written == REVISED.strip() and len(gw.of(NodeRole.PLANNING)) == 1
    assert result["dropped_still_missing"] == []
    assert "All 2 listed item(s) are stated" in review


@pytest.mark.parametrize("second_rewrite, second_check, why", [
    (RESTORED, _missing("the message greeting", ""), "restores nothing more"),
    (RESTORED, "no idea", "could not be checked"),
    (RESTORED.replace("Email greeting", "A greeting"), _missing("", ""), "lost content"),
])
def test_a_restore_that_does_not_help_or_loses_content_is_not_written(
        tmp_path, monkeypatch, caplog, second_rewrite, second_check, why):
    gw = _Gateway([_missing("the message greeting", ""), second_check],
                  [REVISED, second_rewrite])
    written, review, result = _run(tmp_path, monkeypatch, gw)

    assert written == REVISED.strip()
    assert why in caplog.text
    assert result["dropped_still_missing"] == [
        "- greeting template for messages — still missing: the message greeting"]
    assert "1 of 2 listed item(s) are still not stated" in review


def test_what_is_still_missing_after_the_one_try_is_recorded(tmp_path, monkeypatch, caplog):
    gw = _Gateway([_missing("the message greeting", "the import"), _missing("", "the import")],
                  [REVISED, RESTORED])
    written, review, result = _run(tmp_path, monkeypatch, gw)

    assert written == RESTORED.strip() and len(gw.of(NodeRole.PLANNING)) == 2
    assert result["dropped_still_missing"] == [
        "- export/import round trip — still missing: the import"]
    assert "## Dropped requirements after the rewrite" in review
    assert "still missing: the import" in review
    assert "Still missing from the requirements after the rewrite (1 of 2" in caplog.text


def test_a_check_with_no_verdict_rewrites_nothing_and_says_so(tmp_path, monkeypatch, caplog):
    gw = _Gateway(["I cannot tell."], [REVISED])
    written, review, result = _run(tmp_path, monkeypatch, gw)

    assert written == REVISED.strip() and len(gw.of(NodeRole.PLANNING)) == 1
    assert "dropped_still_missing" not in result
    assert "Not checked" in review and "is not known" in caplog.text


def test_it_still_runs_when_the_review_rewrite_was_refused(tmp_path, monkeypatch):
    lossy = REVISED.replace("Email greeting", "A greeting")
    gw = _Gateway([_missing("the message greeting", ""), _missing("", "")],
                  [lossy, RESTORED])
    written, _review, result = _run(tmp_path, monkeypatch, gw)

    assert result["rewrite_refused"] and written == RESTORED.strip() and result["revised"]


@pytest.mark.parametrize("passes, product, critique", [
    (0, PRODUCT, CRITIQUE),
    (1, "", CRITIQUE),
    (1, PRODUCT, json.dumps({"dropped_requirements": [], "followup_questions": []})),
])
def test_no_check_without_a_list_a_source_or_passes(tmp_path, monkeypatch, passes, product, critique):
    class _Off(_Config):
        spec_dropped_restore_passes = passes

    gw = _Gateway([], [REVISED], critique)
    _written, review, _result = _run(tmp_path, monkeypatch, gw, config=_Off(), product=product)

    assert len(gw.of(NodeRole.DOC_REVIEWER)) == 1
    assert spec_dropped.HEADING not in review


def test_the_list_is_read_without_its_overflow_row_or_repeats():
    assert spec_dropped.listed(
        ["a  b", "a b", "3 further items omitted; the above are the most severe", ""]) == ["a b"]
    assert spec_dropped.listed("not a list") == []


@pytest.mark.parametrize("reply, expected", [
    (_missing("", "none", "Nothing."), {}),
    (_missing("x", "", "y"), {1: "x", 3: "y"}),
    # an item not answered is not taken for restored
    (_missing("", ""), {3: ""}),
    ('```json\n{"items": [{"n": "1", "missing": ["a", "b"]}, {"n": 9, "missing": "z"}]}\n```',
     {1: "a; b", 2: "", 3: ""}),
    ('{"items": [{"n": 1, "missing": ""}, {"n": 2, "missing": "cut', {2: "", 3: ""}),
    ('{"items": []}', None),
    ('{"items": [{"n": 1}]}', None),
    ("yes, all there", None),
])
def test_reading_the_check(reply, expected):
    assert spec_dropped.parse(reply, 3) == expected


@pytest.mark.parametrize("value, expected", [(None, 1), (0, 0), (9, 3), ("x", 1)])
def test_the_passes_are_configured(value, expected):
    from harness.gateway import create_gateway_from_config

    throttle = {} if value is None else {"spec_dropped_restore_passes": value}
    gateway = create_gateway_from_config({"node_throttle": throttle})
    assert gateway.config.spec_dropped_restore_passes == expected


def test_the_passes_are_known_typed_documented_and_shipped():
    import pathlib

    from harness import cli

    root = pathlib.Path(cli.__file__).resolve().parent.parent
    key = "spec_dropped_restore_passes"
    assert f"node_throttle.{key}" in cli._TYPE_SCHEMA
    assert key in (root / "config" / "config_help.md").read_text()
    assert json.loads((root / "config" / "config.json").read_text())["node_throttle"][key] == 1
