"""Which acceptance criteria need a screen to verify them (ADR-0016).

An API test can prove the data is right and say nothing about whether anybody
can see it. lumina 01a23d2a recorded "Quick actions are hidden when contact
channels are absent" as passed, with no quick actions anywhere in the app.

So a criterion states which checks it needs. The scenario writer says; a
deterministic floor adds ``screen`` when the criterion's own words name
something seen or done on a page. Checks are only ever added, never removed:
a later model answer cannot quietly make a criterion easier to pass.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Iterable
from typing import Any, Optional

logger = logging.getLogger(__name__)

CHECK_API = "api"
CHECK_SCREEN = "screen"

#: Things a user sees or does on a page. A wrong match costs one extra screen
#: test; a miss lets an API test pass a criterion nobody can see.
_SCREEN_RE = re.compile(
    r"\b("
    r"screen|page|dashboard|button|click(s|ed|ing)?|tap(s|ped|ping)?|modal|"
    r"dialog|toast|banner|badge|icon|tooltip|dropdown|checkbox|menu|sidebar|"
    r"card|inline|focus(ed)?|display(s|ed|ing)?|show(s|n|ing)?|hidden|visible|"
    r"appears?|render(s|ed|ing)?|empty state|quick actions?|"
    r"notification cent(er|re)|feed|label reads|user interface|UI"
    r")\b",
    re.IGNORECASE,
)

_UI_EXTENSIONS = (".tsx", ".jsx")
_CLIENT_SOURCE_EXTENSIONS = (".tsx", ".jsx", ".ts", ".js", ".vue", ".svelte")
_TEST_FILE_RE = re.compile(r"(\.(test|spec)\.[a-z]+$)|(^|/)__tests__/")

#: loop_counter key: stories already told once about a missing screen file.
DIRECTED_KEY = "screen_files_directed"

def names_screen(text: str) -> bool:
    return bool(_SCREEN_RE.search(text or ""))


def app_has_screens(workspace_path: str, stories: Iterable[dict]) -> bool:
    """Is this an application with a browser UI, built or planned?

    Without one there is no screen to check, and asking for a screen check
    would leave the criterion unverifiable for good.
    """
    for story in stories:
        for path in story.get("scope_files") or []:
            p = str(path).replace("\\", "/")
            if p.endswith(_UI_EXTENSIONS) or p.startswith("client/"):
                return True
    try:
        from harness.client_build import find_client_packages

        return bool(find_client_packages(workspace_path))
    except Exception:  # noqa: BLE001 — detection must not break the run
        return False


def screen_files(scope_files: Iterable[str]) -> list[str]:
    """The planned files of a story that draw something in the browser."""
    out: list[str] = []
    for raw in scope_files or []:
        path = str(raw).strip().replace("\\", "/")
        if not path or _TEST_FILE_RE.search(path):
            continue
        if path.endswith(_UI_EXTENSIONS) or (
            path.startswith("client/src/")
            and path.endswith(_CLIENT_SOURCE_EXTENSIONS)
        ):
            out.append(path)
    return out


def missing_screen_files(
    workspace_path: str, scope_files: Iterable[str], modified_files: Iterable[str],
) -> list[str]:
    """Planned client files of a story that were never created.

    A file with the same stem among ``modified_files`` or under ``client/src``
    counts, so a plan that said ``.jsx`` is satisfied by the ``.tsx`` the stack
    requires.
    """
    def _stem(path: str) -> str:
        return os.path.splitext(os.path.basename(path))[0].casefold()

    from harness import app_shell

    written = {_stem(str(p)) for p in modified_files or []
               if not app_shell.unwritten(workspace_path, str(p))}
    for root, dirs, names in os.walk(os.path.join(workspace_path, "client", "src")):
        dirs[:] = [d for d in dirs if d not in ("node_modules", "dist", "__tests__")]
        written |= {
            _stem(n) for n in names
            if n.endswith(_CLIENT_SOURCE_EXTENSIONS) and not _TEST_FILE_RE.search(n)
            and not app_shell.unwritten(workspace_path, os.path.relpath(
                os.path.join(root, n), workspace_path))
        }
    return [
        path for path in screen_files(scope_files)
        if (not os.path.isfile(os.path.join(workspace_path, path))
            or app_shell.unwritten(workspace_path, path))
        and _stem(path) not in written
    ]


def missing_files_directive(story_key: str, missing: list[str]) -> str:
    return (
        "[Planned screen files missing]\n"
        f"{story_key} was planned with these screen files and they do not "
        "exist:\n"
        + "\n".join(f"- {p}" for p in missing)
        + "\nCreate them and render them from the application, so the "
        "story's screen criteria can be seen by a user. If the behaviour "
        "already lives in another file, say which and change nothing. You "
        "are asked once."
    )


def _repeated_policy_copies(conn: Any, app: str, stories: list[dict]) -> set[int]:
    """Row ids of policy copies that owe no screen check of their own.

    A policy criterion (ADR-0004) is copied into every story it constrains, and
    each copy has its API check. What a browser shows for the rule is checked
    once: on the first copy in a story that plans a screen, else the first.
    """
    from harness import spec_criteria, story_state

    copies: dict[str, list[tuple[bool, int]]] = {}
    for story in stories:
        planned = bool(screen_files(story.get("scope_files") or []))
        for ac in story_state.list_acceptance_criteria(conn, app, story["id"]):
            text = str(ac.get("text") or "")
            if text.startswith("[NFR:") and not ac.get("manual"):
                # Title and steps: a story may state its own criterion under a
                # title the policy also uses.
                same = " ".join(spec_criteria.statement(
                    text, ac.get("detail") or "").split()).casefold()
                copies.setdefault(same, []).append((planned, int(ac["id"])))
    repeated: set[int] = set()
    for rows in copies.values():
        carrier = next((row_id for planned, row_id in rows if planned), rows[0][1])
        repeated.update(row_id for _, row_id in rows if row_id != carrier)
    return repeated


def sync_checks(
    workspace_path: str,
    *,
    story_keys: Optional[Iterable[str]] = None,
    declared: Optional[dict[str, set[str]]] = None,
) -> set[str]:
    """Store the checks each criterion needs and return the screen ones.

    ``declared`` is what the scenario writer said (AC key → checks). The floor
    is applied on top. Covers ``story_keys``, or every story. Returns the AC
    keys, among those covered, that need a screen check. Never raises: with no
    story database there is nothing to hold to account.
    """
    from harness import spec_criteria, story_state

    # A criterion is judged on its title and its steps; make sure the steps are
    # there, including for a database written before they were stored.
    spec_criteria.sync_workspace(workspace_path)
    try:
        app = story_state.app_name_for_workspace(workspace_path)
        conn = story_state.open_story_db(workspace_path=workspace_path)
    except Exception as exc:  # noqa: BLE001
        logger.warning("[screen] story database unavailable: %s", exc)
        return set()
    wanted = set(story_keys) if story_keys is not None else None
    screen: set[str] = set()
    try:
        stories = story_state.list_stories(conn, app)
        has_screens = app_has_screens(workspace_path, stories)
        from harness import layering

        repeated = _repeated_policy_copies(conn, app, stories)
        for story in stories:
            key = story.get("story_key")
            if wanted is not None and key not in wanted:
                continue
            layer = layering.layer_of_story(workspace_path, str(key or ""))
            for ac in story_state.list_acceptance_criteria(conn, app, story["id"]):
                ac_key = ac["ac_key"]
                checks = set((declared or {}).get(ac_key) or ())
                if layer in (layering.FOUNDATION, layering.INTERFACE):
                    # ADR-0019: no screen sits above these stories' criteria.
                    checks.discard(CHECK_SCREEN)
                elif has_screens:
                    if layer == layering.EXPERIENCE or names_screen(spec_criteria.statement(
                            ac.get("text") or "", ac.get("detail") or "")):
                        checks.add(CHECK_SCREEN)
                else:
                    checks.discard(CHECK_SCREEN)
                if CHECK_SCREEN in checks and int(ac["id"]) in repeated:
                    checks.discard(CHECK_SCREEN)
                    checks.add(CHECK_API)
                stored = story_state.add_ac_checks(conn, app, int(ac["id"]), checks)
                if CHECK_SCREEN in stored and not ac.get("manual"):
                    screen.add(ac_key)
    except Exception as exc:  # noqa: BLE001
        logger.warning("[screen] could not record criterion checks: %s", exc)
    finally:
        try:
            conn.close()
        except Exception:  # noqa: BLE001
            pass
    return screen


def unverified(workspace_path: str) -> list[dict[str, str]]:
    """Every criterion that needs a screen check and has not passed one.

    One dict per criterion: ``ac_key``, ``story_key``, ``text``, ``reason``.
    """
    from harness import story_state

    sync_checks(workspace_path)
    try:
        app = story_state.app_name_for_workspace(workspace_path)
        conn = story_state.open_story_db(workspace_path=workspace_path)
    except Exception:  # noqa: BLE001
        return []
    try:
        return story_state.screen_criteria_unverified(conn, app)
    except Exception as exc:  # noqa: BLE001
        logger.warning("[screen] could not list unverified criteria: %s", exc)
        return []
    finally:
        try:
            conn.close()
        except Exception:  # noqa: BLE001
            pass


def format_unverified(rows: list[dict[str, str]]) -> str:
    """The end-of-run block naming each criterion no screen check has passed."""
    lines = [
        "=============== SCREEN CRITERIA UNVERIFIED ===============",
        f"{len(rows)} acceptance criteria describe the screen and have not "
        "been checked on one.",
        "A screen criterion is verified by a browser test in tests/screen/ "
        "(ADR-0016). This build is PARTIAL, not complete.",
        "",
    ]
    for row in rows:
        lines.append(f"  {row['ac_key']}  {row['text'][:80]}")
        lines.append(f"      {row['reason']}")
    lines.append("==========================================================")
    return "\n".join(lines)
