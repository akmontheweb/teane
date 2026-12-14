"""The planned file paths are settled before the build: every Python file can
be imported, and a story's placement names the files the architecture plans
(lumina 01a26f1a: ``app/api/import.py``, and logging placed in two files)."""
from __future__ import annotations

import asyncio
import json

import pytest

from harness import graph, spec_check, spec_paths

PLAN = ["server/app/api/import.py", "server/app/api/birthdays.py",
        "server/app/observability.py", "server/app/services/birthday_date_service.py",
        "server/app/models/settings.py", "server/app/api/settings.py"]

REQUIREMENTS = """# Spec

### Story: STORY-003 — Logging

- **Module placement:** `server/app/core/logging.py`, `server/app/core/middleware.py`

### Story: STORY-013 — Import

- **Contract:** `POST /api/v1/birthdays/import`
- **Module placement:** `server/app/api/import.py` → `server/app/birthday_date_service.py`
"""

ARCHITECTURE = (
    "# Architecture\n\n#### `server/app/api/import.py`\n"
    "Dependencies: `api/birthdays`, `api/import`.\n"
    "It is `from app.api.import import router`. See `POST /api/import`.\n\n"
    "```json\n" + json.dumps({"files": [{"path": p} for p in PLAN]}) + "\n```\n"
)


def _workspace(tmp_path, requirements=REQUIREMENTS, architecture=ARCHITECTURE):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "SPEC_REQUIREMENTS.md").write_text(requirements)
    if architecture is not None:
        (docs / "SPEC_ARCHITECTURE.md").write_text(architecture)
    return docs


def _never(_path: str) -> bool:
    return False


@pytest.mark.parametrize("path, wrong", [
    ("server/app/api/import.py", True),
    ("server/app/global/x.py", True),
    ("server/app/import-export.py", True),
    ("server/app/2fa.py", True),
    ("server/app/import-export/x.py", True),
    ("import.py", True),
    ("birthday-api/app/main.py", False),       # the project root is not a package
    ("server/app/api/__init__.py", False),
    ("server/app/match.py", False),            # a soft keyword imports
    ("server/migrations/001_initial.py", False),
    ("scripts/do-thing.py", False),
    (".github/check-all.py", False),
    ("client/src/import.ts", False),
])
def test_what_cannot_be_imported(path, wrong):
    assert spec_paths.unimportable(path) is wrong


def test_each_bad_name_gets_one_importable_name():
    text = ("`server/app/api/import.py` `import.py` `app/services/class.py` "
            "`server/app/my-jobs.py` `server/app/my_jobs.py` test_*.py <module>.py")
    assert spec_paths.renames([text], _never) == {
        "server/app/api/import.py": "server/app/api/import_routes.py",
        "import.py": "import_routes.py",
        "app/services/class.py": "app/services/class_service.py",
        "server/app/my-jobs.py": "server/app/my_jobs_2.py",   # my_jobs.py is taken
    }


def test_a_file_on_disk_keeps_its_name():
    assert spec_paths.renames(["`app/api/import.py`"], lambda p: True) == {}


def test_renaming_reaches_module_names_and_leaves_urls_alone():
    names = spec_paths.renames([ARCHITECTURE], _never)
    out = spec_paths.apply_renames(ARCHITECTURE, names)

    assert "import.py" not in out
    assert "`api/import_routes`" in out
    assert "from app.api.import_routes import router" in out
    assert "`POST /api/import`" in out
    assert spec_paths.apply_renames(out, names) == out


def test_a_placement_follows_the_plan():
    text = (
        "- **Module placement:** `server/app/services/birthday_date_service.py`\n"
        "- **Module placement:** `server/app/birthday_date_service.py` → "
        "`app/api/birthdays.py`, `server/app/core/gone.py`\n"
        "- **Module placement:** `server/app/core/settings.py`\n"   # two candidates
        "- **Module placement:**\n"
        "  - `server/app/core/logging.py`\n"
        "  - `server/app/observability.py`\n"
        "- **Error paths:** `server/app/core/logging.py`\n"
    )
    out, changes = spec_paths.follow_plan(text, set(PLAN), _never)

    assert out.split("\n") == [
        "- **Module placement:** `server/app/services/birthday_date_service.py`",
        "- **Module placement:** `server/app/services/birthday_date_service.py`, "
        "`app/api/birthdays.py`",
        f"- **Module placement:** {spec_paths.AS_PLANNED}",
        "- **Module placement:**",
        "  - `server/app/observability.py`",
        "- **Error paths:** `server/app/core/logging.py`",
        "",
    ]
    assert len(changes) == 4
    assert spec_paths.follow_plan(out, set(PLAN), _never) == (out, [])


def test_nothing_follows_a_plan_that_cannot_be_read():
    assert spec_paths.follow_plan(REQUIREMENTS, set(), _never) == (REQUIREMENTS, [])


def test_the_documents_on_disk_are_settled_once(tmp_path, caplog):
    docs = _workspace(tmp_path)
    settled = spec_paths.settle(str(tmp_path))

    requirements = (docs / "SPEC_REQUIREMENTS.md").read_text()
    architecture = (docs / "SPEC_ARCHITECTURE.md").read_text()
    assert "import.py" not in requirements + architecture
    assert ("`server/app/api/import_routes.py` → "
            "`server/app/services/birthday_date_service.py`") in requirements.replace(
                "`, `", "` → `")
    assert "core/logging.py" not in requirements
    assert "`POST /api/v1/birthdays/import`" in requirements
    assert "could not import" in caplog.text and "file plan" in caplog.text
    # The system prompt was assembled from the documents before.
    assert settled and settled.apply(REQUIREMENTS) == requirements
    assert not spec_paths.settle(str(tmp_path))


def test_before_the_architecture_only_names_are_settled(tmp_path):
    docs = _workspace(tmp_path, architecture=None)
    spec_paths.settle(str(tmp_path), follow=False)

    requirements = (docs / "SPEC_REQUIREMENTS.md").read_text()
    assert "import_routes.py" in requirements and "core/logging.py" in requirements


def test_once_there_is_code_the_placements_are_left(tmp_path):
    docs = _workspace(tmp_path)
    (tmp_path / "server" / "app" / "api").mkdir(parents=True)
    (tmp_path / "server" / "app" / "api" / "import.py").write_text("x = 1\n")
    spec_paths.settle(str(tmp_path))

    requirements = (docs / "SPEC_REQUIREMENTS.md").read_text()
    assert "server/app/api/import.py" in requirements and "core/logging.py" in requirements


def test_a_finished_check_still_covers_the_settled_requirements(tmp_path):
    docs = _workspace(tmp_path)
    stamp = spec_check._Stamp(spec_check._sha(REQUIREMENTS), "0" * 64, "resolve", True)
    (docs / "SPEC_CHECK.md").write_text(stamp.line() + "\n# Specification check\n")
    spec_paths.settle(str(tmp_path))

    first = (docs / "SPEC_CHECK.md").read_text().split("\n")[0]
    assert spec_check._sha((docs / "SPEC_REQUIREMENTS.md").read_text()) in first


@pytest.mark.parametrize("gate, followed", [("REQUIREMENTS", False), ("ARCHITECTURE", True)])
def test_the_discovery_review_settles_its_documents(tmp_path, monkeypatch, gate, followed):
    docs = _workspace(tmp_path)

    async def _reviewed(state):
        return {"node_state": {}}

    monkeypatch.setattr(graph, "_review_discovery_spec", _reviewed)
    monkeypatch.setattr(graph, "get_gateway", lambda: None)
    asyncio.run(graph.spec_review_node(
        {"current_gate": gate, "workspace_path": str(tmp_path)}))

    requirements = (docs / "SPEC_REQUIREMENTS.md").read_text()
    assert "import_routes.py" in requirements
    assert ("core/logging.py" not in requirements) is followed


def test_both_writers_are_told_the_rules():
    import pathlib

    from harness.architecture_inventory import ARCHITECTURE_INVENTORY_INSTRUCTION

    skill = pathlib.Path(spec_paths.__file__).parent / "skills" / "docgen" / "requirements_doc.md"
    assert "Every Python file must be importable" in skill.read_text()
    assert "cannot be imported" in ARCHITECTURE_INVENTORY_INSTRUCTION
    assert "`Module placement` names a file" in ARCHITECTURE_INVENTORY_INSTRUCTION
