"""What past runs proved, offered to the next one (ADR-0024).

Three things, all kept in one SQLite file outside any workspace, so they
outlive a fresh build:

* **Fixes.** When a build that failed goes green, each error that was failing
  is stored with the change after which it was gone and what that took. A
  change after which the build did not go green is never stored.
* **Hints.** When the same error fails again, in any workspace, repair is
  shown the earlier change. A hint that keeps not helping is dropped.
* **Repeats.** Every error repair worked on is counted per run, fixed or not.
  One that keeps coming back deserves a check or standard guidance in teane.

The first half of this module is pure: what "the same error" means, and the
``ledger`` kept under ``loop_counter[KEY]`` while a build is failing. The
second half is the store. Nothing here may stop a build: :class:`Store`
logs and answers with nothing when its file cannot be used.
"""

from __future__ import annotations

import difflib
import hashlib
import logging
import os
import re
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass, fields
from datetime import datetime, timezone
from typing import Any, Iterable, Iterator, Mapping, Optional

logger = logging.getLogger(__name__)

KEY = "learned_fixes"


# ---------------------------------------------------------------------------
# 1. What "the same error" means
# ---------------------------------------------------------------------------

#: Text the harness puts around what actually failed.
_WRAPPERS = (
    re.compile(r"^Acceptance criterion \S+ is not satisfied.*?"
               r"acceptance test failed\):\s*", re.S),
    re.compile(r"^Production module `[^`]*` failed to import \((?P<code>\w+)\)"
               r"(?: at \S+)?:\s*", re.S),
)
_CODE_PREFIX = re.compile(r"^(?:TEST_FAILURE|PROD_IMPORT_SMOKE):")
#: ``pkg.mod.SomeError: text``: the exception says more than the code does.
_EXCEPTION = re.compile(
    r"^(?:[A-Za-z_]\w*\.)*(?P<code>[A-Z]\w*(?:Error|Exception|Warning|Exit))"
    r"(?::\s*|$)")
#: What differs between two sightings of one error.
_VARIES = (
    (re.compile(r"\b[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}\b", re.I), "<id>"),
    (re.compile(r"\b0x[0-9a-f]+\b|\b(?=[0-9a-f]*\d)[0-9a-f]{12,}\b", re.I), "<id>"),
    (re.compile(r"(?:[A-Za-z]:)?(?:[\w.~@-]*/){2,}[\w.@-]*"), "<path>"),
    (re.compile(r"\b\d+(?:\.\d+)*\b"), "#"),
)
#: The line of a tool's output that says what went wrong.
_SAYS_WHY = re.compile(
    r"\berror\b|not found|failed to|cannot|can't|unexpected", re.I)
_TS_ERROR = re.compile(r"^.*?(?=error TS\d+)")
_STATUS = re.compile(r"assert\s+([1-5]\d\d)\s*==\s*([1-5]\d\d)\b")
_BODY = re.compile(
    r"""["'](?:code|detail)["']\s*:\s*["']([^"']{3,80})["']"""
    r"|\b(Internal Server Error|Method Not Allowed|Not Found)\b")
#: An error of one of these kinds stops the rest of the build from being
#: looked at, so what else was failing is hidden by it and not fixed.
_HIDES = re.compile(
    r"SyntaxError|IndentationError|ImportError|ModuleNotFoundError|NameError|"
    r"PROD_IMPORT_SMOKE|^STATIC_|MISSING_DEP")


def signature(err: Mapping[str, Any]) -> str:
    """One error as it would read in another build, as ``"<code>: <what>"``.

    ``""`` when nothing in it would tell it from an unrelated failure: "a list
    was empty" says something about that application's data, and a fix for it
    would be shown for every empty list.
    """
    code = _CODE_PREFIX.sub("", str(err.get("error_code") or ""))
    text = str(err.get("message") or "").strip()
    for wrapper in _WRAPPERS:
        found = wrapper.match(text)
        if found:
            code = found.groupdict().get("code") or code
            text = text[found.end():]
    while (found := _EXCEPTION.match(text)) and found.end():
        code, text = found["code"], text[found.end():]
    if not code or code.startswith("SCREEN_"):
        return ""  # a screen's faults are described, not named
    if code in ("AssertionError", "ACCEPTANCE_GAP"):
        return _refused_request(text)
    lines = [ln.strip() for ln in text.strip().splitlines()]
    what = lines[0] if lines else ""
    if code.endswith("_FAILED"):
        # "The frontend build failed" is true of every one; the output is below.
        what = next((ln for ln in lines[1:] if _SAYS_WHY.search(ln)), "")
        what = _TS_ERROR.sub("", what)
    for varies, name in _VARIES:
        what = varies.sub(name, what)
    what = " ".join(what.split())[:300]
    if not re.search(r"[A-Za-z]{3}", what.replace("<id>", "").replace("<path>", "")):
        return ""
    if re.match(r"# validation errors? for ", what):
        return ""  # which field and why is on the lines below, per model
    return f"{code}: {what}"


def _refused_request(text: str) -> str:
    """A failed assertion, when it is about how a request was answered."""
    status = _STATUS.search(text)
    body = _BODY.search(text)
    said = next((g for g in body.groups() if g), "") if body else ""
    if status and status[1] == status[2]:
        status = None
    if not status and not said:
        return ""
    if (status and status[1].startswith("5")) or said == "Internal Server Error":
        return ""  # anything at all may have raised behind it
    for varies, name in _VARIES:
        said = varies.sub(name, said)
    answered = f"answered {status[1]} where {status[2]} was expected" if status else (
        "answered")
    return f"Request {answered}" + (f" ({said})" if said else "")


def _id(sig: str) -> str:
    return hashlib.sha1(sig.encode("utf-8", "replace")).hexdigest()[:12]


# ---------------------------------------------------------------------------
# 2. The ledger: what is failing now, and what was changed since
# ---------------------------------------------------------------------------

_CRITERION = re.compile(r"^Acceptance criterion (\S+) is not satisfied")
#: The checks that run after a green build. Only the check that found an error
#: can say it is gone: a green build does not look for it.
BATCH, SECURITY, DEPLOYMENT = "batch", "security", "deployment"
_SCANNERS = re.compile(
    r"^(?:BANDIT|SEMGREP|TRIVY|GITLEAKS|GITLEAKS-FALLBACK):", re.I)
#: A scanner told to look away reports nothing, which is not a fix.
_SILENCED = re.compile(r"^\+.*(?:#\s*nosec\b|\bnosemgrep\b)", re.M | re.I)


def _gate(code: str) -> str:
    if _SCANNERS.match(code):
        return SECURITY
    # Sealing a batch means acceptance and everything before it has passed.
    return DEPLOYMENT if code.startswith("DEPLOYMENT_") else BATCH


def _ledger(raw: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "open": {},     # id -> entry, see observe()
        "changes": {},  # number -> {"files": [...], "diff": str}
        "next": 1,      # number of the next change
        "rounds": 0,    # repair rounds since the last build
        "spent": 0.0,   # session spend at the last build
    }
    if isinstance(raw, Mapping):
        base.update({k: raw[k] for k in base if k in raw})
    base["open"] = {
        k: {"gate": "", "hides": False, **v} for k, v in base["open"].items()}
    base["changes"] = dict(base["changes"])
    return base


@dataclass
class Seen:
    """What one build said about the errors repair is working on."""

    #: (id, signature, rounds, cost) to add to the run's tally.
    worked: list[tuple[str, str, int, float]]
    #: Hints that were shown and did not help.
    missed: list[int]


def observe(
    raw: Any, errors: Iterable[Mapping[str, Any]], spent: float, *,
    built: bool = True, cut_short: bool = False,
) -> tuple[dict[str, Any], Seen]:
    """The ledger after a check failed.

    ``built``: the build found these errors; otherwise a later check may have.
    ``cut_short``: the build stopped before it ran the tests, so it says
    nothing about an error it did not mention.
    """
    led = _ledger(raw)
    now: dict[str, dict[str, Any]] = {}
    hidden = cut_short or not built
    arrived: list[str] = []  # new errors of a kind that stops a build
    for err in errors:
        if not isinstance(err, Mapping) or (
            str(err.get("severity", "error")).lower() == "warning"):
            continue
        sig = signature(err)
        code = str(err.get("error_code") or "")
        known = led["open"].get(_id(sig)) if sig else None
        standing = known is not None and not known["gone"]
        if not standing and _HIDES.search(code):
            arrived.append(_id(sig) if sig else "")
        if sig:
            found = now.setdefault(_id(sig), {
                "error": sig, "gate": "" if built else _gate(code),
                "criteria": [],
                "hides": bool(known and standing and known["hides"]),
            })
            criterion = _CRITERION.match(str(err.get("message") or ""))
            if criterion:
                found["criteria"].append(criterion[1])

    # One that appeared as others disappeared hides them, and goes on doing so
    # for as long as it stands.
    if arrived and any(not e["gone"] and not e["gate"] and k not in now
                       for k, e in led["open"].items()):
        hidden = True
        for key in filter(None, arrived):
            now[key]["hides"] = True
    hidden = hidden or any(found["hides"] for found in now.values())

    rounds = int(led["rounds"])
    working = [e for e in led["open"].values() if not e["gone"]]
    share = max(0.0, spent - led["spent"]) / len(working) if working else 0.0
    seen = Seen(worked=[], missed=[])
    for key, entry in led["open"].items():
        if not entry["gone"] and rounds:
            entry["rounds"] += rounds
            entry["cost"] += share
            seen.worked.append((key, entry["error"], rounds, share))
        if key in now:
            back = entry["gone"]
            if entry["hint"] and (entry["changes"] or back):
                seen.missed.append(entry["hint"])
                entry["hint"] = 0
            elif entry["hint"] and rounds:
                # Nothing was edited, so it was not tried: show it again.
                entry["shown"] = [i for i in entry["shown"] if i != entry["hint"]]
                entry["hint"] = 0
            if back:
                entry["gate"] = entry["gate"] or now[key]["gate"]
            entry["gone"] = False
            entry["hides"] = now[key]["hides"]
            entry["criteria"] = entry["criteria"] + [
                c for c in now[key]["criteria"] if c not in entry["criteria"]]
            if rounds or back:
                entry["changes"] = []
        elif not hidden and not entry["gate"]:
            entry["gone"] = True
    for key, found in now.items():
        if key not in led["open"]:
            led["open"][key] = {
                **found, "rounds": 0, "cost": 0.0, "changes": [],
                "gone": False, "hint": 0, "shown": [],
            }
            seen.worked.append((key, found["error"], 0, 0.0))
    led["rounds"], led["spent"] = 0, spent
    return _trim(led), seen


def changed(raw: Any, files: Iterable[str], diff: str) -> dict[str, Any]:
    """The ledger after a repair round; ``diff`` is ``""`` when nothing on
    disk changed."""
    led = _ledger(raw)
    if not led["open"]:
        return led
    led["rounds"] += 1
    if diff:
        number = led["next"]
        led["next"] = number + 1
        led["changes"][str(number)] = {"files": sorted(files), "diff": diff}
        for entry in led["open"].values():
            if not entry["gone"]:
                entry["changes"] = [*entry["changes"], number]
    return led


@dataclass
class Fix:
    """An error, and the change after which it was gone for good."""

    key: str
    error: str
    rounds: int
    cost: float
    files: list[str]
    diff: str
    #: The hint repair was shown when it got there, or 0.
    hint: int


def green(
    raw: Any, spent: float,
) -> tuple[dict[str, Any], list[Fix], Seen]:
    """After a green build: what it proved, and the ledger that is left.

    An error a later check found stays, marked gone; :func:`settled` proves it.
    """
    led = _ledger(raw)
    rounds = int(led["rounds"])
    working = [e for e in led["open"].values() if not e["gone"]]
    share = max(0.0, spent - led["spent"]) / len(working) if working else 0.0
    seen = Seen(worked=[], missed=[])
    for key, entry in led["open"].items():
        if not entry["gone"] and rounds:
            entry["rounds"] += rounds
            entry["cost"] += share
            seen.worked.append((key, entry["error"], rounds, share))
        entry["gone"] = True
    proven = [k for k, e in led["open"].items() if not e["gate"]]
    fixes = _fixes(led, proven)
    for key in proven:
        del led["open"][key]
    led["rounds"], led["spent"] = 0, spent
    return (_trim(led) if led["open"] else {}), fixes, seen


def settled(
    raw: Any, gate: str, *, deferred: Iterable[str] = (),
    scanners: Optional[Iterable[str]] = None,
) -> tuple[dict[str, Any], list[Fix]]:
    """What a later check proved by passing, and the ledger that is left.

    ``deferred`` are the criteria a batch was sealed without: still failing
    when their repair rounds ran out, or not checked again. ``scanners`` are
    those that ran to the end; another's findings stay open.
    """
    led, deferred = _ledger(raw), set(deferred)
    ran = None if scanners is None else {s.lower() for s in scanners}
    answered = [
        k for k, e in led["open"].items()
        if e["gate"] == gate and e["gone"]
        and (ran is None or e["error"].split(":", 1)[0].lower() in ran)]
    fixes = _fixes(led, [
        k for k in answered if not deferred & set(led["open"][k]["criteria"])])
    for key in answered:
        del led["open"][key]
    return (_trim(led) if led["open"] else {}), [
        f for f in fixes if gate != SECURITY or not _SILENCED.search(f.diff)]


def given_up(
    raw: Any, errors: Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
    """The ledger without errors that stopped failing the build while still
    there."""
    led = _ledger(raw)
    for err in errors:
        led["open"].pop(_id(signature(err)), None)
    return _trim(led) if led["open"] else {}


def _fixes(led: dict[str, Any], keys: Iterable[str]) -> list[Fix]:
    out = []
    for key in keys:
        entry = led["open"][key]
        changes = [led["changes"][str(n)] for n in entry["changes"]
                   if str(n) in led["changes"]]
        out.append(Fix(
            key=key, error=entry["error"], rounds=entry["rounds"],
            cost=entry["cost"], hint=entry["hint"],
            files=sorted({f for c in changes for f in c["files"]}),
            diff="\n".join(c["diff"] for c in changes),
        ))
    return out


def _trim(led: dict[str, Any]) -> dict[str, Any]:
    """Drop the changes nothing open refers to: this travels in the state."""
    used = {str(n) for e in led["open"].values() for n in e["changes"]}
    led["changes"] = {n: c for n, c in led["changes"].items() if n in used}
    return led


def forget(loop_counter: dict[str, Any]) -> None:
    """The failures ended some other way than by being fixed."""
    loop_counter.pop(KEY, None)


# ---------------------------------------------------------------------------
# 3. What a round changed
# ---------------------------------------------------------------------------

def contents(workspace: str, files: Iterable[str]) -> dict[str, Optional[str]]:
    """Each file's text by workspace-relative path; None when it is absent.
    One that is not text, or is outside the workspace, is left out."""
    root = os.path.realpath(workspace)
    out: dict[str, Optional[str]] = {}
    for name in files:
        if not name:
            continue
        full = os.path.realpath(os.path.join(root, name))
        if not full.startswith(root + os.sep):
            continue
        rel = os.path.relpath(full, root).replace(os.sep, "/")
        try:
            with open(full, encoding="utf-8") as fh:
                out[rel] = fh.read()
        except FileNotFoundError:
            out[rel] = None
        except (OSError, UnicodeDecodeError):
            continue
    return out


def diff_since(
    workspace: str, before: Mapping[str, Optional[str]], *, limit: int,
) -> tuple[list[str], str]:
    """``(files, diff)`` between ``before`` and the disk. The smallest file's
    diff comes first and what does not fit in ``limit`` is named instead."""
    after = contents(workspace, before)
    diffs: dict[str, str] = {}
    for rel, old in before.items():
        new = after.get(rel, old)
        if new == old:
            continue
        diffs[rel] = "\n".join(difflib.unified_diff(
            (old or "").splitlines(), (new or "").splitlines(),
            f"a/{rel}" if old is not None else "/dev/null",
            f"b/{rel}" if new is not None else "/dev/null",
            n=2, lineterm=""))
    return sorted(diffs), _fit(sorted(diffs.values(), key=len), limit)


def _fit(parts: list[str], limit: int) -> str:
    kept: list[str] = []
    size = 0
    for i, part in enumerate(parts):
        if size + len(part) > limit:
            room = limit - size
            if room >= 200:
                kept.append(part[:room].rsplit("\n", 1)[0] + "\n[... cut]")
                i += 1
            if i < len(parts):
                kept.append(f"[{len(parts) - i} more file(s) changed]")
            break
        kept.append(part)
        size += len(part)
    return "\n".join(kept)


# ---------------------------------------------------------------------------
# 4. The store
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Config:
    """``learned_fixes`` in config.json. A state without the section (a test,
    a caller that is not a run) leaves the whole mechanism off."""

    enabled: bool = False
    path: str = "~/.harness/learned_fixes.db"
    #: Earlier fixes shown in one repair round.
    max_hints: int = 2
    #: Characters of change kept per fix.
    max_change_chars: int = 3000
    #: Fixes kept for one error; the least useful goes first.
    max_fixes_per_error: int = 3
    #: A hint that failed this many times more often than it helped is dropped.
    drop_after_misses: int = 2
    #: Runs an error must come up in to be reported as a repeat.
    report_after_runs: int = 3

    @classmethod
    def from_section(cls, section: Any) -> "Config":
        if not isinstance(section, Mapping) or not section:
            return cls()
        known = {f.name for f in fields(cls)}
        return cls(**{"enabled": True, **{
            k: v for k, v in section.items() if k in known and v is not None}})


@dataclass(frozen=True)
class Hint:
    """An earlier fix, as repair is shown it."""

    id: int
    key: str
    error: str
    rounds: int
    diff: str


@dataclass(frozen=True)
class Repeat:
    """An error that came up in several runs."""

    error: str
    runs: int
    apps: int
    rounds: int
    cost: float
    fixed: int
    last_seen: str
    files: str


_SCHEMA = """
CREATE TABLE IF NOT EXISTS seen (
    error_key TEXT NOT NULL, run TEXT NOT NULL,
    error TEXT NOT NULL, workspace TEXT NOT NULL,
    rounds INTEGER NOT NULL DEFAULT 0, cost_usd REAL NOT NULL DEFAULT 0,
    fixed INTEGER NOT NULL DEFAULT 0, last_at TEXT NOT NULL,
    PRIMARY KEY (error_key, run));
CREATE TABLE IF NOT EXISTS fixes (
    id INTEGER PRIMARY KEY, error_key TEXT NOT NULL, error TEXT NOT NULL,
    run TEXT NOT NULL, workspace TEXT NOT NULL,
    files TEXT NOT NULL, change TEXT NOT NULL,
    rounds INTEGER NOT NULL, cost_usd REAL NOT NULL,
    helped INTEGER NOT NULL DEFAULT 0, missed INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL, UNIQUE (error_key, change));
"""


def _redacted(text: str) -> str:
    """Without secrets. Raises rather than answer with the text as it was."""
    from harness.redactor import SecretScanner, get_redactor

    scanner = get_redactor() or SecretScanner()
    return scanner.redact_text(text)[0]


class Store:
    """The file. Every method is safe to call in a build: a fault is logged
    and nothing is learned or suggested."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.path = os.path.expanduser(
            os.environ.get("TEANE_LEARNED_FIXES_DB", "").strip() or cfg.path)

    @contextmanager
    def _open(self) -> Iterator[sqlite3.Connection]:
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        conn = sqlite3.connect(self.path, timeout=5)
        try:
            with conn:
                conn.executescript(_SCHEMA)
                yield conn
        finally:
            conn.close()

    def _try(self, what: str, action: Any, default: Any) -> Any:
        if not self.cfg.enabled:
            return default
        try:
            with self._open() as conn:
                return action(conn)
        except Exception as exc:  # noqa: BLE001 — never at the build's expense
            logger.warning("[learned_fixes] could not %s: %s", what, exc)
            return default

    def note(self, seen: Seen, *, run: str, workspace: str) -> None:
        """Add one build's tally, and count the hints that did not help."""
        if not seen.worked and not seen.missed:
            return
        at = datetime.now(timezone.utc).isoformat(timespec="seconds")

        def action(conn: sqlite3.Connection) -> None:
            conn.executemany(
                "INSERT INTO seen (error_key, run, error, workspace, rounds, "
                "cost_usd, last_at) VALUES (?,?,?,?,?,?,?) "
                "ON CONFLICT (error_key, run) DO UPDATE SET "
                "rounds = rounds + excluded.rounds, "
                "cost_usd = cost_usd + excluded.cost_usd, fixed = 0, "
                "last_at = excluded.last_at",
                [(k, run, _redacted(e), workspace, r, c, at)
                 for k, e, r, c in seen.worked])
            conn.executemany(
                "UPDATE fixes SET missed = missed + 1 WHERE id = ?",
                [(i,) for i in seen.missed])

        self._try("note what is failing", action, None)

    def save(self, fixes: Iterable[Fix], *, run: str, workspace: str) -> int:
        """Keep what was proved. Returns how many new fixes that were."""
        fixes = list(fixes)
        if not fixes:
            return 0
        at = datetime.now(timezone.utc).isoformat(timespec="seconds")

        def action(conn: sqlite3.Connection) -> int:
            new = 0
            for fix in fixes:
                conn.execute(
                    "UPDATE seen SET fixed = 1 WHERE error_key = ? AND run = ?",
                    (fix.key, run))
                if fix.hint:
                    conn.execute(
                        "UPDATE fixes SET helped = helped + 1 WHERE id = ?",
                        (fix.hint,))
                    continue
                if not fix.diff:
                    continue
                new += conn.execute(
                    "INSERT OR IGNORE INTO fixes (error_key, error, run, "
                    "workspace, files, change, rounds, cost_usd, created_at) "
                    "VALUES (?,?,?,?,?,?,?,?,?)",
                    (fix.key, _redacted(fix.error), run, workspace,
                     ", ".join(fix.files),
                     _redacted(_fit([fix.diff], self.cfg.max_change_chars)),
                     fix.rounds, fix.cost, at)).rowcount
                conn.execute(
                    "DELETE FROM fixes WHERE error_key = ? AND id NOT IN ("
                    "SELECT id FROM fixes WHERE error_key = ? "
                    "ORDER BY helped - missed DESC, id DESC LIMIT ?)",
                    (fix.key, fix.key, max(1, self.cfg.max_fixes_per_error)))
            return new

        return int(self._try("save a fix", action, 0))

    def hints(
        self, led: dict[str, Any], *, workspace: str,
    ) -> tuple[dict[str, Any], list[Hint]]:
        """Earlier fixes for what is failing, and the ledger that remembers
        they were shown. No hint is shown twice for one failure."""
        wanted = {k: e for k, e in _ledger(led)["open"].items()
                  if not e["gone"] and not e["hint"]}
        if not wanted or self.cfg.max_hints <= 0:
            return led, []

        def action(conn: sqlite3.Connection) -> list[Hint]:
            found: list[Hint] = []
            for key, entry in wanted.items():
                if len(found) >= self.cfg.max_hints:
                    break
                rows = conn.execute(
                    "SELECT id, error, rounds, change FROM fixes "
                    "WHERE error_key = ? AND missed - helped < ? "
                    "ORDER BY helped - missed DESC, workspace = ? DESC, id DESC",
                    (key, self.cfg.drop_after_misses, workspace))
                for row in rows:
                    if row[0] not in entry["shown"]:
                        found.append(Hint(row[0], key, *row[1:]))
                        break
            return found

        hints = self._try("look up earlier fixes", action, [])
        led = _ledger(led)
        for hint in hints:
            entry = led["open"][hint.key]
            entry["hint"] = hint.id
            entry["shown"] = [*entry["shown"], hint.id]
        return led, hints

    def repeats(self, *, run: str = "", at_least: int = 0) -> list[Repeat]:
        """Errors that came up in several runs, the costliest first. With
        ``run``, only those that came up in that run as well."""
        def action(conn: sqlite3.Connection) -> list[Repeat]:
            return [Repeat(*row) for row in conn.execute(
                "SELECT error, COUNT(*), COUNT(DISTINCT workspace), "
                "SUM(rounds), SUM(cost_usd), SUM(fixed), MAX(last_at), "
                "COALESCE((SELECT files FROM fixes f "
                "  WHERE f.error_key = s.error_key "
                "  ORDER BY helped - missed DESC, id DESC LIMIT 1), '') "
                "FROM seen s GROUP BY error_key "
                "HAVING COUNT(*) >= ? AND (? = '' OR SUM(run = ?) > 0) "
                "ORDER BY SUM(cost_usd) DESC, SUM(rounds) DESC, COUNT(*) DESC",
                (at_least or max(2, self.cfg.report_after_runs), run, run))]

        return self._try("list repeated errors", action, [])


def as_hints(hints: Iterable[Hint]) -> str:
    """The section of the repair prompt. ``""`` without hints."""
    hints = list(hints)
    if not hints:
        return ""
    lines = [
        "", "## Fixed before",
        "An earlier build failed with the same error. This is the change "
        "after which it was gone and the build passed. The code may have been "
        "another application's: carry over what the change does, not its "
        "names, and ignore it where the cause here is a different one.",
    ]
    for hint in hints:
        lines += ["", f"### {hint.error}", "```diff", hint.diff, "```"]
    return "\n".join(lines) + "\n"


def as_report(repeats: Iterable[Repeat]) -> str:
    """The repeats as text for a person. ``""`` when there are none."""
    lines = []
    for r in repeats:
        lines.append(f"  - {r.error}")
        lines.append(
            f"      {r.runs} runs, {r.apps} app(s), {r.rounds} repair "
            f"round(s), ${r.cost:.2f}; fixed in {r.fixed}; last "
            f"{r.last_seen[:10]}"
            + (f"; last fix changed {r.files}" if r.files else ""))
    return "\n".join(lines)
