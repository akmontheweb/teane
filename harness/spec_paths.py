"""The file paths the specifications plan, settled before anything is built.

Two faults found on lumina run 01a26f1a, both readable off the documents:

* The plan held ``server/app/api/import.py``. ``import`` is a Python keyword,
  so no ``import`` statement can load the module. The requirements writer
  chose the name and the architecture copied it into the file plan.
* A story placed its logging in ``server/app/core/logging.py`` and the
  architecture, which the build follows, in ``server/app/observability.py``:
  two places for one thing.

:func:`settle` renames every planned Python file that cannot be imported, in
both documents, then makes each story's ``Module placement`` follow the
architecture's file plan. Both are edits of the text, decided by reading it:
no model is asked. A file already on disk is a fact and is never renamed.
"""

from __future__ import annotations

import keyword
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Callable, Iterable

logger = logging.getLogger(__name__)

#: A path to a Python file, or a bare file name, wherever it stands.
_PY_RE = re.compile(
    r"(?<![\w.\-/])((?:[\w.\-]+/)*[\w\-][\w.\-]*\.py)(?![\w\-/])")
#: Directories whose files are run or loaded by path, never imported by name.
_RUN_AS_FILES = {"migrations", "versions", "alembic", "scripts", "bin", "tools"}
#: What a keyword used as a module name is completed with, by its directory.
_SUFFIX = {
    "api": "routes", "routes": "routes", "routers": "routes",
    "services": "service", "models": "model", "schemas": "schema",
    "repositories": "repository",
}

_PLACEMENT_RE = re.compile(
    r"^(?P<prefix>.*?\*\*Module placement(?::\*\*|\*\*:))(?P<rest>.*)$")
_CONTINUED_RE = re.compile(r"^(?P<prefix>[ \t]+(?:[-*+]|\d+[.)]))[ \t]+(?!\*\*).*$")
_TICKS_RE = re.compile(r"`([^`\s]+)`")
_FILE_RE = re.compile(r"[\w.\-@\[\]]+(?:/[\w.\-@\[\]]+)*\.[A-Za-z0-9]+")
_BARE_EXTENSIONS = {
    "py", "ts", "tsx", "js", "jsx", "vue", "svelte", "sql", "css", "html",
    "json", "toml", "yaml", "yml", "md", "go", "rs", "java", "kt", "rb", "cs",
}
#: Written where none of the files a placement named is in the plan.
AS_PLANNED = "as the architecture's file plan says"

# ---------------------------------------------------------------------------
# Names that cannot be imported
# ---------------------------------------------------------------------------


def _bad(name: str) -> bool:
    return keyword.iskeyword(name) or not name.isidentifier()


def unimportable(path: str) -> bool:
    """Is ``path`` a Python file no ``import`` statement can name? The first
    directory may be hyphenated: it is the project root, not a package."""
    parts = path.removeprefix("./").split("/")
    if not parts[-1].endswith(".py"):
        return False
    dirs = parts[:-1]
    if any(d in _RUN_AS_FILES or (d.startswith(".") and d != "..") for d in dirs):
        return False
    if _bad(parts[-1][:-3]):
        return True
    return any(keyword.iskeyword(d) or (i and d != ".." and not d.isidentifier())
               for i, d in enumerate(dirs))


def _identifier(name: str, suffix: str) -> str:
    out = re.sub(r"\W", "_", name)
    if keyword.iskeyword(out):
        return f"{out}_{suffix}"
    return out if out.isidentifier() else f"m_{out}"


def _importable_path(path: str, taken: set[str]) -> str:
    parts = path.split("/")
    dirs = [d if d in (".", "..") or not (keyword.iskeyword(d) or (i and not d.isidentifier()))
            else _identifier(d, "pkg") for i, d in enumerate(parts[:-1])]
    stem = parts[-1][:-3]
    if _bad(stem):
        stem = _identifier(stem, _SUFFIX.get(dirs[-1] if dirs else "", "module"))
    out, n = "/".join([*dirs, f"{stem}.py"]), 1
    while out in taken:
        n += 1
        out = "/".join([*dirs, f"{stem}_{n}.py"])
    return out


def renames(texts: Iterable[str], exists: Callable[[str], bool]) -> dict[str, str]:
    """``{planned path: importable path}`` for the Python files ``texts`` name
    that cannot be imported and are not on disk."""
    named = sorted({p for text in texts for p in _PY_RE.findall(text or "")})
    wrong = [p for p in named if unimportable(p) and not exists(p)]
    taken = set(named)
    out: dict[str, str] = {}
    for path in (p for p in wrong if "/" in p):
        out[path] = _importable_path(path, taken)
        taken.add(out[path])
    for name in (p for p in wrong if "/" not in p):
        # A bare file name means the planned file of that name, if only one.
        full = {new.rsplit("/", 1)[-1] for old, new in out.items()
                if old.rsplit("/", 1)[-1] == name}
        out[name] = full.pop() if len(full) == 1 else _importable_path(name, taken)
    return out


def apply_renames(text: str, names: dict[str, str]) -> str:
    """``text`` with each renamed file under its new name: the path, and where
    it is named as a module (`` `api/import` ``, ``app.api.import``)."""
    for old in sorted(names, key=len, reverse=True):
        new = names[old]
        text = re.sub(rf"(?<![\w.\-/]){re.escape(old)}(?![\w\-/])", new, text)
        before, after = old[:-3].split("/"), new[:-3].split("/")
        for size in range(len(before), 1, -1):
            was, now = before[-size:], after[-size:]
            text = text.replace(f"`{'/'.join(was)}`", f"`{'/'.join(now)}`")
            text = re.sub(rf"(?<![\w./]){re.escape('.'.join(was))}(?!\w)",
                          ".".join(now), text)
    return text


# ---------------------------------------------------------------------------
# Placements that disagree with the file plan
# ---------------------------------------------------------------------------


def _is_file(token: str) -> bool:
    return bool(_FILE_RE.fullmatch(token)) and (
        "/" in token or token.rsplit(".", 1)[-1] in _BARE_EXTENSIONS)


def _planned(token: str, plan: set[str], exists: Callable[[str], bool]) -> str:
    """The path a placement should name for ``token``: itself when the plan or
    the disk has it, the plan's only file of that name, else ``""``."""
    path = token.lstrip("./")
    if path in plan or exists(token) or any(p.endswith("/" + path) for p in plan):
        return token
    same = [p for p in plan if p.rsplit("/", 1)[-1] == path.rsplit("/", 1)[-1]]
    return same[0] if len(same) == 1 else ""


def follow_plan(
    requirements: str, plan: set[str], exists: Callable[[str], bool],
) -> tuple[str, list[str]]:
    """``requirements`` with every ``Module placement`` naming only files of
    ``plan``, and one line for each path changed."""
    if not plan:
        return requirements, []
    out: list[str] = []
    changes: list[str] = []
    inside = False
    for line in requirements.split("\n"):
        head = _PLACEMENT_RE.match(line)
        continued = None if head else (_CONTINUED_RE.match(line) if inside else None)
        inside = bool(head or continued)
        match = head or continued
        if not match:
            out.append(line)
            continue
        kept: list[str] = []
        changed = False
        for token in (t for t in _TICKS_RE.findall(line) if _is_file(t)):
            now = _planned(token, plan, exists)
            if now != token:
                changed = True
                changes.append(f"{token} -> {now or 'not in the file plan, removed'}")
            if now and now not in kept:
                kept.append(now)
        if not changed:
            out.append(line)
        elif kept:
            out.append(f"{match['prefix']} " + ", ".join(f"`{p}`" for p in kept))
        elif head:
            out.append(f"{match['prefix']} {AS_PLANNED}")
    return "\n".join(out), changes


# ---------------------------------------------------------------------------
# The documents of a workspace
# ---------------------------------------------------------------------------


@dataclass
class Settled:
    """What :func:`settle` changed; false when nothing."""

    names: dict[str, str] = field(default_factory=dict)
    moved: list[str] = field(default_factory=list)
    plan: set[str] = field(default_factory=set)
    exists: Callable[[str], bool] = os.path.exists

    def __bool__(self) -> bool:
        return bool(self.names or self.moved)

    def apply(self, text: str) -> str:
        """The same changes to a text made from the documents before."""
        return follow_plan(apply_renames(text, self.names), self.plan, self.exists)[0]


def _read(path: str) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return fh.read()
    except OSError:
        return ""


def settle(workspace: str, *, follow: bool = True) -> Settled:
    """Settle the file paths in ``docs/SPEC_REQUIREMENTS.md`` and
    ``docs/SPEC_ARCHITECTURE.md``. Placements follow the plan only with
    ``follow`` (false while the architecture is still to be written) and while
    the workspace holds no source: after that the code is what says where
    things are. Never raises for a document it cannot read or write."""
    from harness import spec_check
    from harness.architecture_inventory import parse_inventory
    from harness.graph import _workspace_has_source_files
    from harness.metrics import write_atomic

    if not workspace:
        return Settled()
    paths = [os.path.join(workspace, "docs", name)
             for name in ("SPEC_REQUIREMENTS.md", "SPEC_ARCHITECTURE.md")]
    requirements, architecture = (_read(p) for p in paths)

    def exists(path: str) -> bool:
        return os.path.exists(os.path.join(workspace, path))

    out = Settled(names=renames([requirements, architecture], exists), exists=exists)
    new_requirements = apply_renames(requirements, out.names)
    new_architecture = apply_renames(architecture, out.names)
    if follow and not _workspace_has_source_files(workspace, skip=("product_spec", "docs")):
        inventory = parse_inventory(new_architecture)
        if inventory.ok:
            out.plan = {entry.path for entry in inventory.files}
    new_requirements, out.moved = follow_plan(new_requirements, out.plan, exists)

    for path, before, after in zip(paths, (requirements, architecture),
                                   (new_requirements, new_architecture)):
        if after == before:
            continue
        try:
            write_atomic(path, after)
        except OSError as exc:
            logger.warning("[spec_paths] Could not write %s: %s", path, exc)
            continue
        if path == paths[0]:
            # A file path is not a criterion: the specification check that
            # covered the text still does.
            spec_check.restamp(path, before, after)
    if out.names:
        logger.warning(
            "[spec_paths] Renamed planned file(s) Python could not import: %s",
            "; ".join(f"{a} -> {b}" for a, b in sorted(out.names.items())))
    if out.moved:
        logger.warning(
            "[spec_paths] Made the requirements' module placements follow the "
            "architecture's file plan: %s", "; ".join(dict.fromkeys(out.moved)))
    return out
