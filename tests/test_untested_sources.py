"""Source files left without a test, and the screens of an app on Postgres."""

import asyncio
import types

import pytest

from harness import graph, screen_probe
from harness import test_generation as tg
from harness.test_generation import untested_sources


def _put(root, rel, text):
    (root / rel).parent.mkdir(parents=True, exist_ok=True)
    (root / rel).write_text(text)


def test_files_with_logic_and_no_test_are_named(tmp_path):
    _put(tmp_path, "client/src/Pets.tsx", "export const Pets = () => <p/>;\n")
    _put(tmp_path, "client/src/api.ts", "export function get() { return 1 }\n")
    _put(tmp_path, "client/src/types.ts", "export type F = (x: string) => void;\n")
    _put(tmp_path, "client/src/main.tsx", "render(() => 1)\n")
    _put(tmp_path, "server/dates.py", "def today():\n    return 1\n")
    _put(tmp_path, "server/__init__.py", "")
    _put(tmp_path, "client/src/api.test.ts", "it('x', () => {})\n")
    _put(tmp_path, "server/tests/test_x.py", "# @tests: server/dates.py\n")
    sources = ["client/src/Pets.tsx", "client/src/api.ts", "client/src/types.ts",
               "client/src/main.tsx", "server/dates.py", "server/__init__.py"]
    assert untested_sources(str(tmp_path), sources) == ["client/src/Pets.tsx"]


def test_an_app_on_postgres_is_probed_when_its_database_can_be_replaced(tmp_path):
    _put(tmp_path, "server/requirements.txt", "psycopg[binary]\n")
    assert not screen_probe._runs_on_sqlite(str(tmp_path))
    _put(tmp_path, "server/config.py",
         "from pydantic_settings import BaseSettings\n"
         "class Settings(BaseSettings):\n    database_url: str = ''\n")
    assert screen_probe._runs_on_sqlite(str(tmp_path))
    _put(tmp_path, "server/requirements.txt", "asyncpg\n")
    assert not screen_probe._runs_on_sqlite(str(tmp_path))


class _Author:
    """Answers with one test file each time, for as long as it has any."""

    def __init__(self, *sources):
        self.left = list(sources)
        self.prompts = []

    async def dispatch(self, *, messages, budget_remaining_usd, **kw):
        self.prompts.append([m["content"] for m in messages if m["role"] == "user"][-1])
        text = "I have nothing to add."
        if self.left:
            src = self.left.pop(0)
            name = src.rsplit("/", 1)[-1][:-3]
            text = (f"<<<CREATE_FILE>>>\nfile: tests/test_{name}.py\ncontent:\n"
                    f"# @tests: {src}\ndef test_{name}():\n    assert True\n"
                    "<<<END_CREATE_FILE>>>\n")
        return types.SimpleNamespace(
            content=text, usage=None, tool_calls=None, finish_reason="stop",
            model="m"), budget_remaining_usd

    def aggregate_tokens(self, tracker, usage, role=None):
        return tracker


@pytest.mark.parametrize("answers, asked", [(3, 3), (1, 2)])
def test_the_author_is_asked_for_the_files_it_left_out(tmp_path, monkeypatch, answers, asked):
    sources = [f"app/{n}.py" for n in ("one", "two", "three")]
    for s in sources:
        _put(tmp_path, s, "def f():\n    return 1\n")
    _put(tmp_path, "requirements.txt", "pytest\n")
    author = _Author(*sources[:answers])
    monkeypatch.setattr(graph, "get_gateway", lambda: author)

    async def run_tests(*a, **kw):
        raise RuntimeError("stop here")

    monkeypatch.setattr(tg, "_run_tests", run_tests)
    with pytest.raises(RuntimeError, match="stop here"):
        asyncio.run(tg.test_generation_node({
            "workspace_path": str(tmp_path), "budget_remaining_usd": 5.0,
            "current_batch_id": 2, "batch_modified_files": sources,
            "modified_files": ["app/earlier.py", *sources], "messages": [],
            "loop_counter": {}, "node_state": {},
            "test_generation_config": {
                "enabled": True, "characterization_unit_tier": False,
                "spec_consistency_review": False, "max_untested_reprompts": 2},
        }))
    assert len(author.prompts) == asked
    # Asking again names only what is missing, and stops when it brings nothing.
    assert "app/one.py" not in author.prompts[1] and "app/two.py" in author.prompts[1]


def test_files_of_earlier_batches_stay_on_the_sessions_list(tmp_path, monkeypatch):
    """The node returned the batch's list as the session's, so what earlier
    batches had changed was missing from the final commit and the reports."""
    _put(tmp_path, "app/one.py", "def f():\n    return 1\n")
    monkeypatch.setattr(graph, "get_gateway", lambda: _Author("app/one.py"))
    monkeypatch.setattr(tg, "_plan_test_runs", lambda *a, **kw: [])
    out = asyncio.run(tg.test_generation_node({
        "workspace_path": str(tmp_path), "budget_remaining_usd": 5.0,
        "current_batch_id": 2, "batch_modified_files": ["app/one.py"],
        "modified_files": ["app/earlier.py", "app/one.py"], "messages": [],
        "loop_counter": {}, "node_state": {},
        "test_generation_config": {
            "enabled": True, "characterization_unit_tier": False,
            "spec_consistency_review": False},
    }))
    assert out["modified_files"][:2] == ["app/earlier.py", "app/one.py"]
    assert "tests/test_one.py" in out["modified_files"]


def test_a_react_package_gets_a_browser_whatever_it_tests_first(tmp_path):
    from harness.test_generation import _ensure_js_test_env

    (tmp_path / "client").mkdir()
    (tmp_path / "client" / "package.json").write_text('{"dependencies": {"react": "19"}}')
    _ensure_js_test_env(str(tmp_path), ["client/src/dates.test.ts"])
    assert "jsdom" in (tmp_path / "client" / "jest.config.cjs").read_text()
