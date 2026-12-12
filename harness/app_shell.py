"""An empty application that builds and starts before any story is written.

A new build's first batch used to be the first time anything was installed,
imported or bundled, so a fault in the toolchain, the lock files or the
harness's own build files was handed to repair as the story's fault. For the
supported shape (ADR-0015) the harness lays down the smallest application,
builds it, starts it, and the stories then fill it.

``main.py`` and ``App.tsx`` are *placeholders*: until a story changes one it
counts as not yet written. ``CREATE_FILE`` replaces an untouched shell file,
the inventory check still reports it, and the client build gate refuses a
frontend whose components are not mounted, and a run that ends with one
unwritten is partial. Wherever the harness asks whether work exists, a file it
owns or an unchanged shell file is nobody's work (:func:`scaffold`) — so the
shell cannot make an unfinished application look finished.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re

from harness import appbuild
from harness.architecture_inventory import parse_inventory

logger = logging.getLogger(__name__)

MANIFEST = ".teane/shell.json"
SERVER_ENTRY = "server/app/main.py"

_MAIN_PY = '''"""The application."""

from fastapi import FastAPI


def create_app() -> FastAPI:
    """Build the application. Routers are included here."""
    return FastAPI()
'''

_CLOCK_PY = '''"""The one place the application reads the time."""

from datetime import date, datetime, timezone


def now() -> datetime:
    """The current instant, in UTC."""
    return datetime.now(timezone.utc)


def today() -> date:
    """The current date, in UTC."""
    return now().date()
'''

_APP_TSX = """export default function App() {
  return <main />
}
"""

_SERVER_FILES = {
    "server/__init__.py": "",
    "server/app/__init__.py": "",
    SERVER_ENTRY: _MAIN_PY,
    "server/app/clock.py": _CLOCK_PY,
    "server/requirements.txt": "fastapi\nuvicorn\npydantic-settings\n",
}
_CLIENT_FILES = {
    "client/package.json": '{\n  "name": "client",\n  "version": "0.0.0"\n}\n',
    appbuild.APP_ROOT_FILE: _APP_TSX,
}
PLACEHOLDERS = (SERVER_ENTRY, appbuild.APP_ROOT_FILE)
#: Shell files no story is expected to change.
_COMPLETE = ("server/__init__.py", "server/app/__init__.py", "server/app/clock.py",
             *appbuild.ENTRY_FILES)
_TEST_HELPERS = ("setuptests", "test-setup", "test-utils", "testutils", "setup")


def _digest(path: str) -> str:
    """Of what the file says: a formatter's spacing, semicolons, quotes and
    trailing commas are not writing it (prettier on ``App.tsx`` made the
    empty frontend count as written)."""
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            text = fh.read()
    except OSError:
        return ""
    text = re.sub(r"[\s;]+", "", text).replace('"', "'")
    text = re.sub(r",(?=[)\]}>])", "", text)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _recorded(workspace: str) -> dict[str, str]:
    try:
        with open(os.path.join(workspace, MANIFEST), encoding="utf-8") as fh:
            data = json.load(fh)
        return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def untouched(workspace: str, rel: str) -> bool:
    """Is ``rel`` still exactly the file the shell wrote?"""
    rel = os.path.normpath(rel).replace(os.sep, "/")
    wrote = _recorded(workspace).get(rel)
    return bool(wrote) and _digest(os.path.join(workspace, rel)) == wrote


def _harness_file(workspace: str, rel: str) -> bool:
    """The harness's own bookkeeping, or a build file it owns here."""
    return rel.startswith(".teane/") or (
        rel in appbuild.OWNED_PATHS and appbuild.is_harness_owned(workspace))


def scaffold(workspace: str, rel: str) -> bool:
    """Is ``rel`` no sign that anybody did any work: the harness's own file,
    or one the shell wrote that is unchanged."""
    rel = os.path.normpath(rel).replace(os.sep, "/")
    return _harness_file(workspace, rel) or untouched(workspace, rel)


def unwritten(workspace: str, rel: str) -> bool:
    """Is ``rel`` no screen anybody built: the harness's own file, or a
    placeholder still empty. The shell's other files are really there."""
    rel = os.path.normpath(rel).replace(os.sep, "/")
    return _harness_file(workspace, rel) or (
        rel in PLACEHOLDERS and untouched(workspace, rel))


def nothing_to_write(workspace: str, rel: str) -> bool:
    """Has a story that planned ``rel`` nothing to do to it: the harness owns
    it, or the shell wrote it complete. The shell's other unchanged files
    (the placeholders, the dependency lists) are still the story's to write."""
    rel = os.path.normpath(rel).replace(os.sep, "/")
    return _harness_file(workspace, rel) or (
        rel in _COMPLETE and untouched(workspace, rel))


def files(workspace: str) -> list[str]:
    """What the shell wrote that exists, for commit lists."""
    wrote = [*_recorded(workspace), MANIFEST]
    return [p for p in wrote if os.path.isfile(os.path.join(workspace, p))]


def placeholders(workspace: str) -> list[str]:
    """The placeholder files no story has written yet."""
    return [p for p in PLACEHOLDERS if untouched(workspace, p)]


def _has_source(workspace: str, rel: str, suffixes: tuple[str, ...]) -> bool:
    for _root, dirs, files in os.walk(os.path.join(workspace, rel)):
        dirs[:] = [d for d in dirs if d not in ("node_modules", "dist", "__pycache__")]
        if any(f.endswith(suffixes) for f in files):
            return True
    return False


def seed(workspace: str, architecture: str) -> list[str]:
    """Write the halves of the shell this new application still lacks.

    A half is written only when the architecture's file inventory names its
    entry file (another layout is left alone) and the workspace has no source
    for it. Returns the paths written.
    """
    listed = {e.path for e in parse_inventory(architecture or "").files}
    shell: dict[str, str] = {}
    if SERVER_ENTRY in listed and not _has_source(workspace, "server", (".py",)):
        shell.update(_SERVER_FILES)
    if (appbuild.APP_ROOT_FILE in listed
            and not os.path.isfile(os.path.join(workspace, "client", "package.json"))
            and not _has_source(workspace, "client/src", (".ts", ".tsx", ".js", ".jsx"))):
        shell.update(_CLIENT_FILES)
    # Client files the sync below seeds; once there they are the story's to
    # write, like the shell's own.
    seeded = [p for p in (*appbuild.ENTRY_FILES, "client/tailwind.theme.js")
              if not os.path.exists(os.path.join(workspace, p))]
    written: list[str] = []
    for rel, body in shell.items():
        path = os.path.join(workspace, rel)
        if os.path.exists(path):
            continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(body)
        written.append(rel)
    if not written:
        return []
    # The harness's own merge of the manifests and its client entry files,
    # before recording: what is recorded is what a story will find.
    written += [p for p in appbuild.sync_build_files(workspace) if p not in written]
    record = _recorded(workspace)
    record.update({rel: _digest(os.path.join(workspace, rel))
                   for rel in written if rel in shell or rel in seeded})
    os.makedirs(os.path.join(workspace, ".teane"), exist_ok=True)
    with open(os.path.join(workspace, MANIFEST), "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=2, sort_keys=True)
        fh.write("\n")
    return written


def unmounted(workspace: str) -> list[str]:
    """Components that exist while ``App.tsx`` is still the shell's: written
    pages nothing shows."""
    if not untouched(workspace, appbuild.APP_ROOT_FILE):
        return []
    out: list[str] = []
    base = os.path.join(workspace, "client", "src")
    for root, dirs, files in os.walk(base):
        dirs[:] = [d for d in dirs if d not in ("node_modules", "__tests__", "test", "tests")]
        for name in files:
            if (not name.endswith((".tsx", ".jsx")) or ".test." in name
                    or ".spec." in name
                    or name.rsplit(".", 1)[0].lower() in _TEST_HELPERS):
                continue
            rel = os.path.relpath(os.path.join(root, name), workspace).replace(os.sep, "/")
            if rel not in (appbuild.APP_ROOT_FILE, "client/src/main.tsx"):
                out.append(rel)
    return sorted(out)
